// Copyright (c) 2026 FlopSter Studios (borrowllm.com). All rights reserved.
// MMAScout-Pascal (sm_61 / GTX 1080 Ti) — Standalone Qwen4-35B-A3B Inference Engine.
#pragma once

#include "basalt/scout/pascal/basalt_reader.hpp"
#include "basalt/scout/pascal/tokenizer.hpp"
#include "basalt/scout/shared_kv_radix.hpp"

#include <cstdint>
#include <functional>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::scout::pascal {

struct PascalEngineConfig {
    uint32_t kv_page_tokens    = 64;
    uint32_t kv_vram_pages     = 256;    // 256 * 64 = 16,384 tokens (~320 MiB FP16 KV)
    uint32_t vram_reserve_mib  = 1024;   // WDDM / driver safety margin on 11 GiB GTX 1080 Ti
    uint32_t max_expert_slots  = 0;      // 0 = auto-size from remaining free VRAM
    bool     kv_q4             = true;   // Q4_0 Paged KV cache (3.55x smaller: 128k=720 MiB, 256k=1.44 GiB)
    bool     enable_mtp        = true;   // Native 1-layer Qwen4 MTP speculative decoding
    int      mtp_draft_k       = 1;      // Speculative draft tokens per verify step (1..3, default: 1)
    bool     verbose           = true;
};

struct SamplingParams {
    int   max_tokens  = 128;
    float temperature = 0.0f;  // 0.0 = greedy argmax
    int   top_k       = 20;
    float top_p       = 0.95f;
    uint64_t seed     = 42;
};

struct PascalRunStats {
    int prompt_tokens         = 0;
    int generated_tokens      = 0;
    double prefill_ms         = 0.0;
    double decode_ms          = 0.0;
    uint64_t expert_vram_hits = 0;
    uint64_t expert_vram_miss = 0;
    uint32_t kv_matched_pages = 0;
    uint32_t kv_new_pages     = 0;
    uint64_t mtp_drafted      = 0;
    uint64_t mtp_accepted     = 0;
};

struct DevTensor {
    void*        ptr        = nullptr;
    const float* scales_ptr = nullptr; // fp32[out] per-row scales for BASALT_ROW_I8 (head_i8 / dense_i8)
    uint32_t     type_id    = 0;
    uint64_t     bytes      = 0;
    int          ne0        = 0; // K (in_dim)
    int          ne1        = 0; // M (out_dim)
};

class PascalQwen4Engine {
public:
    PascalQwen4Engine() = default;
    ~PascalQwen4Engine();

    PascalQwen4Engine(const PascalQwen4Engine&) = delete;
    PascalQwen4Engine& operator=(const PascalQwen4Engine&) = delete;

    bool load(const std::string& basalt_path, const PascalEngineConfig& cfg, std::string& err);
    void unload();

    const Qwen4Meta& meta() const { return reader_.meta(); }
    const Qwen4Tokenizer& tokenizer() const { return tokenizer_; }
    SharedKvRadixCache& kv_cache() { return *kv_cache_; }

    // Reset recurrent GDN/PLE state for a fresh sequence
    void reset_sequence_state();

    // Forward a single token at `pos` (0-indexed) using physical KV page `phys_page_id`
    // and active `page_table` (length >= pos / page_tokens + 1).
    // If `compute_logits` is true, runs LM head and populates `d_logits_`.
    bool forward_token(int32_t token_id, int pos,
                       const std::vector<uint32_t>& page_table,
                       bool compute_logits,
                       std::string& err);

    bool forward_batch(const int32_t* token_ids, int start_pos, int T,
                       const std::vector<uint32_t>& page_table,
                       bool compute_last_logits,
                       std::string& err);

    // Sample next token from `d_logits_`
    int32_t sample_next(const SamplingParams& sp);

    // High-level generation (with optional streaming token callback)
    bool generate(const std::vector<int32_t>& prompt_tokens,
                  const SamplingParams& sp,
                  std::vector<int32_t>& out_tokens,
                  PascalRunStats& stats,
                  std::string& err,
                  std::function<bool(int32_t, const std::string&)> on_token = nullptr,
                  uint64_t swarm_id = 0);

    // Cache stats
    uint64_t expert_vram_slots() const { return expert_slots_.size(); }
    uint64_t expert_hits() const { return expert_hits_; }
    uint64_t expert_misses() const { return expert_misses_; }
    bool     has_mtp() const { return mtp_ready_; }

private:
    struct MtpWeights {
        DevTensor pre_fc_norm_emb, pre_fc_norm_hidden;
        DevTensor fc_embedding, fc_hidden;
        DevTensor hc_attn_norm, hc_attn_down, hc_attn_up, hc_attn_inject;
        DevTensor hc_mlp_norm,  hc_mlp_down,  hc_mlp_up,  hc_mlp_inject;
        DevTensor hc_mixer_norm, hc_mixer_down, hc_mixer_up;
        DevTensor attn_q, attn_k, attn_v, attn_o;
        DevTensor attn_q_norm, attn_k_norm;
        DevTensor mlp_gate, mlp_sh_gate_inp;
        DevTensor mlp_sh_gate, mlp_sh_up, mlp_sh_down;
    };

    struct LayerWeights {
        bool is_qsa = false;
        // Hyper-connections (attn + ffn)
        DevTensor hc_attn_norm, hc_attn_down, hc_attn_up, hc_attn_inject;
        DevTensor hc_ffn_norm,  hc_ffn_down,  hc_ffn_up,  hc_ffn_inject;
        // GDN weights
        DevTensor attn_qkv, attn_gate, ssm_out;
        DevTensor ssm_alpha, ssm_beta, ssm_conv1d, ssm_dt_bias, ssm_norm, ssm_a;
        // QSA weights
        DevTensor attn_q, attn_k, attn_v, attn_output;
        DevTensor attn_q_norm, attn_k_norm;
        // MoE shared + router
        DevTensor ffn_gate_inp, ffn_gate_inp_shexp;
        DevTensor ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
    };

    struct ExpertSlot {
        int layer             = -1;
        int expert_id         = -1;
        uint8_t* d_ptr        = nullptr;
        float nvfp4_scales[3] = {1.0f, 1.0f, 1.0f}; // {s_gate, s_up, s_down} for NVFP4 expert blobs
    };

    bool upload_tensor(const std::string& name, DevTensor& dst, std::string& err);
    bool load_mtp(std::string& err);
    bool init_expert_cache(std::string& err);
    bool ensure_expert_resident(int layer, int expert_id, int stage_slot, uint8_t*& d_blob_out, float nvfp4_scales_out[3], std::string& err);
    bool prepare_ple_token(int32_t token_id, std::string& err);
    bool prepare_ple_batch(const int32_t* token_ids, int T, bool save_spec_ckpts, std::string& err);
    bool forward_batch_internal(const int32_t* token_ids, int start_pos, int T,
                                const std::vector<uint32_t>& page_table,
                                bool compute_last_logits,
                                bool compute_all_logits,
                                bool save_spec_ckpts,
                                std::string& err);
    void rollback_to_spec_ckpt(int ckpt_idx);
    int32_t mtp_step(const float* d_R_in, int32_t next_tok, int pos, bool full_draft);
    int32_t sample_from_logits(const float* d_logits_row, const SamplingParams& sp);

    PascalEngineConfig cfg_{};
    BasaltReader reader_;
    Qwen4Tokenizer tokenizer_;
    std::unique_ptr<SharedKvRadixCache> kv_cache_;

    void* stream_      = nullptr; // cudaStream_t (compute)
    void* copy_stream_ = nullptr; // cudaStream_t (async H2D expert DMA)
    void* copy_events_[16] = {};  // cudaEvent_t per expert stage slot
    bool loaded_  = false;

    // Dense weights in VRAM
    DevTensor tok_embd_;
    DevTensor output_w_;
    DevTensor output_hc_norm_, output_hc_down_, output_hc_up_;
    DevTensor ple_key_, ple_value_, ple_norm_key_, ple_norm_query_, ple_norm_conv_, ple_conv1d_;
    std::vector<LayerWeights> layers_;
    std::vector<void*> owned_dev_ptrs_;

    // Recurrent state (GDN + PLE)
    std::vector<float*> d_gdn_state_;      // 30 layers x [128 * 32 * 128]
    std::vector<float*> d_gdn_conv_state_; // 30 layers x [8192 * 3]
    float* d_ple_hist_ = nullptr;          // [8192 * 9]
    int32_t ple_prev_[2] = {-1, -1};
    uint64_t ple_table_file_off_ = 0;
    float* h_ple_emb_pinned_ = nullptr;    // [2048]
    float* d_ple_emb_        = nullptr;    // [2048]

    // Paged KV cache pool in VRAM (managed by SharedKvRadixCache)
    uint16_t* d_k_pool_    = nullptr; // FP16 KV (when !cfg_.kv_q4)
    uint16_t* d_v_pool_    = nullptr;
    uint8_t*  d_k_pool_q4_ = nullptr; // Q4_0 KV (when cfg_.kv_q4)
    uint8_t*  d_v_pool_q4_ = nullptr;
    uint32_t* d_page_table_ = nullptr;
    uint32_t  max_page_table_len_ = 0;
    int       n_qsa_layers_ = 10;

    // Activation scratch buffers in VRAM
    float* d_R_          = nullptr; // [hc * n_embd] = [8192]
    float* d_xn_         = nullptr; // [8192]
    float* d_lo_         = nullptr; // [256]
    float* d_gated_      = nullptr; // [8192]
    float* d_mixed_      = nullptr; // [2048]
    float* d_inject_     = nullptr; // [4]
    float* d_block_out_  = nullptr; // [2048]
    float* d_qkv_        = nullptr; // [8192]
    float* d_gdn_h_      = nullptr; // [8192]
    float* d_gdn_alpha_  = nullptr; // [32]
    float* d_gdn_beta_   = nullptr; // [32]
    float* d_gdn_gate_   = nullptr; // [32]
    float* d_gdn_o_      = nullptr; // [4096]
    float* d_gdn_z_      = nullptr; // [4096]
    float* d_gdn_y_      = nullptr; // [4096]
    float* d_q_full_     = nullptr; // [16 * 512 = 8192]
    float* d_q_cur_      = nullptr; // [16 * 256 = 4096]
    float* d_k_cur_      = nullptr; // [2 * 256 = 512]
    float* d_v_cur_      = nullptr; // [2 * 256 = 512]
    float* d_attn_out_   = nullptr; // [4096]
    float* d_attn_gated_ = nullptr; // [4096]
    float* d_ple_key_    = nullptr; // [8192]
    float* d_ple_val_    = nullptr; // [2048]
    float* d_ple_nk_     = nullptr; // [8192]
    float* d_ple_nq_     = nullptr; // [8192]
    float* d_ple_gate_   = nullptr; // [4]
    float* d_ple_norm_   = nullptr; // [8192]
    float* d_router_log_ = nullptr; // [256]
    int32_t* d_exp_ids_  = nullptr; // [16]
    float* d_exp_wts_    = nullptr; // [16]
    int32_t* h_exp_ids_  = nullptr; // pinned [16]
    float* d_sh_gate_    = nullptr; // [512]
    float* d_sh_up_      = nullptr; // [512]
    float* d_sh_out_     = nullptr; // [2048]
    float* d_exp_parts_  = nullptr; // [top_k * 2048]
    float* d_logits_     = nullptr; // [n_vocab]
    int32_t* d_argmax_   = nullptr; // [1]

    // Batched Prefill / MTP Verification scratch buffers (kMaxBatch = 32, ~11 MiB total)
    static constexpr int kMaxBatch = 32;
    float* d_R_b_          = nullptr; // [kMaxBatch * 8192]
    float* d_xn_b_         = nullptr; // [kMaxBatch * 8192]
    float* d_lo_b_         = nullptr; // [kMaxBatch * 256]
    float* d_gated_b_      = nullptr; // [kMaxBatch * 8192]
    float* d_mixed_b_      = nullptr; // [kMaxBatch * 2048]
    float* d_inject_b_     = nullptr; // [kMaxBatch * 4]
    float* d_block_out_b_  = nullptr; // [kMaxBatch * 2048]
    float* d_qkv_b_        = nullptr; // [kMaxBatch * 8192]
    float* d_gdn_alpha_b_  = nullptr; // [kMaxBatch * 32]
    float* d_gdn_beta_b_   = nullptr; // [kMaxBatch * 32]
    float* d_gdn_z_b_      = nullptr; // [kMaxBatch * 4096]
    float* d_gdn_y_b_      = nullptr; // [kMaxBatch * 4096]
    float* d_q_full_b_     = nullptr; // [kMaxBatch * 8192]
    float* d_k_cur_b_      = nullptr; // [kMaxBatch * 512]
    float* d_v_cur_b_      = nullptr; // [kMaxBatch * 512]
    float* d_attn_gated_b_ = nullptr; // [kMaxBatch * 4096]
    float* d_ple_emb_b_    = nullptr; // [kMaxBatch * 2048]
    float* h_ple_emb_b_pinned_ = nullptr; // pinned [kMaxBatch * 2048]
    float* d_ple_key_b_    = nullptr; // [kMaxBatch * 8192]
    float* d_ple_val_b_    = nullptr; // [kMaxBatch * 2048]
    float* d_router_log_b_ = nullptr; // [kMaxBatch * 256]
    int32_t* d_exp_ids_b_  = nullptr; // [kMaxBatch * 16]
    float* d_exp_wts_b_    = nullptr; // [kMaxBatch * 16]
    int32_t* h_exp_ids_b_  = nullptr; // pinned [kMaxBatch * 16]
    float* d_sh_gate_b_    = nullptr; // [kMaxBatch * 512]
    float* d_sh_up_b_      = nullptr; // [kMaxBatch * 512]
    float* d_sh_out_b_     = nullptr; // [kMaxBatch * 2048]
    float* d_exp_parts_b_  = nullptr; // [kMaxBatch * top_k * 2048]
    float* d_exp_x_pack_   = nullptr; // [kMaxBatch * 2048]
    float* d_exp_mid_pack_ = nullptr; // [kMaxBatch * 512]
    float* d_exp_y_pack_   = nullptr; // [kMaxBatch * 2048]

    // Tier 1 VRAM Expert LRU Cache + Multi-Slot Pinned Host Staging Buffer (zero inter-expert sync!)
    static constexpr int kExpertStageSlots = 16;
    uint8_t* d_expert_pool_  = nullptr;
    uint8_t* h_expert_stage_ = nullptr; // pinned [kExpertStageSlots * expert_slot_bytes_]
    uint64_t expert_slot_bytes_ = 0;
    uint64_t tracked_vram_bytes_ = 0;
    std::vector<ExpertSlot> expert_slots_;
    std::list<int> lru_list_; // front = MRU, back = LRU
    std::unordered_map<uint64_t, std::pair<int, std::list<int>::iterator>> expert_map_;
    uint64_t expert_hits_   = 0;
    uint64_t expert_misses_ = 0;

    // Native MTP Drafter + Multi-Step Speculative Verification Checkpoints (K = 1..3)
    static constexpr int kMaxMtpK = 3;
    bool       mtp_ready_             = false;
    MtpWeights mtp_{};
    uint8_t*   d_mtp_experts_         = nullptr; // All 256 Q2_0 experts resident in VRAM (~216 MiB)
    uint64_t   mtp_expert_blob_bytes_ = 0;
    uint16_t*  d_mtp_k_cache_         = nullptr; // [mtp_max_ctx_, n_head_kv, head_dim] FP16
    uint16_t*  d_mtp_v_cache_         = nullptr;
    int        mtp_max_ctx_           = 0;
    float*     d_mtp_hn_              = nullptr; // [8192]
    float*     d_mtp_h2_              = nullptr; // [8192]
    float*     d_mtp_emb_             = nullptr; // [2048]
    float*     d_mtp_en_              = nullptr; // [2048]
    float*     d_mtp_e2_              = nullptr; // [2048]
    float*     d_mtp_R_               = nullptr; // [8192]
    float*     d_mtp_R_chain_         = nullptr; // [8192] previous chain step's R_mtp
    float*     d_R_last_              = nullptr; // [8192] saved main-model post-L39 R
    float*     d_R_prev_chunk_        = nullptr; // [8192] saved last R from previous prefill chunk
    float*     d_logits_spec_         = nullptr; // [(kMaxMtpK + 1) * n_vocab] for T=K+1 verify
    std::vector<float*> d_gdn_state_ckpt_[kMaxMtpK]; // kMaxMtpK checkpoints x 30 layers
    std::vector<float*> d_gdn_conv_ckpt_[kMaxMtpK];
    float*     d_ple_hist_ckpt_[kMaxMtpK] = {};
    int32_t    ple_prev_ckpt_[kMaxMtpK][2] = {};
    int32_t*   d_mtp_draft_vocab_         = nullptr; // [106056] subset token IDs for 2.34x faster MTP head
    std::vector<int32_t> h_mtp_draft_vocab_;
    int        mtp_draft_vocab_size_      = 0;
};

} // namespace basalt::scout::pascal
