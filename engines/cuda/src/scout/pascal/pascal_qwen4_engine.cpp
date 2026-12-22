// Copyright (c) 2026 FlopSter Studios (borrowllm.com). All rights reserved.
// MMAScout-Pascal (sm_61 / GTX 1080 Ti) — Standalone Qwen4-35B-A3B Inference Engine Implementation.
#include "basalt/scout/pascal/pascal_qwen4_engine.hpp"
#include "basalt/scout/pascal/pascal_qwen4_kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>

namespace basalt::scout::pascal {

namespace {

static const int8_t kHostIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

float host_fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h >> 15) & 1u) << 31;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (man == 0) {
            f = sign;
        } else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) { man <<= 1; --exp; }
            man &= 0x3FFu;
            f = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (man << 13);
    } else {
        f = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

void host_dequant_iq4nl_row(const uint8_t* row, float* out, int dim) {
    for (int b = 0; b < dim / 32; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * 18;
        uint16_t d16 = static_cast<uint16_t>(blk[0] | (blk[1] << 8));
        float d = host_fp16_to_fp32(d16);
        const uint8_t* qs = blk + 2;
        for (int j = 0; j < 16; ++j) {
            out[b * 32 + j]      = d * static_cast<float>(kHostIq4Nl[qs[j] & 0x0Fu]);
            out[b * 32 + j + 16] = d * static_cast<float>(kHostIq4Nl[qs[j] >> 4]);
        }
    }
}

uint64_t row_bytes_for_type(int type_id, int K) {
    switch (type_id) {
        case GGML_F32:    return static_cast<uint64_t>(K) * 4;
        case GGML_F16:    return static_cast<uint64_t>(K) * 2;
        case GGML_BF16:   return static_cast<uint64_t>(K) * 2;
        case GGML_Q8_0:   return static_cast<uint64_t>(K / 32) * 34;
        case GGML_Q4_K:   return static_cast<uint64_t>(K / 256) * 144;
        case GGML_Q5_K:   return static_cast<uint64_t>(K / 256) * 176;
        case GGML_Q6_K:   return static_cast<uint64_t>(K / 256) * 210;
        case GGML_IQ4_XS: return static_cast<uint64_t>(K / 256) * 136;
        case GGML_NVFP4:  return static_cast<uint64_t>(K / 64) * 36;
        default:          return 0;
    }
}

uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

} // namespace

PascalQwen4Engine::~PascalQwen4Engine() {
    unload();
}

void PascalQwen4Engine::unload() {
    if (stream_) {
        cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));
        cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
        stream_ = nullptr;
    }
    for (void* p : owned_dev_ptrs_) {
        if (p) cudaFree(p);
    }
    owned_dev_ptrs_.clear();
    d_gdn_state_.clear();
    d_gdn_conv_state_.clear();

    if (d_expert_pool_)  { cudaFree(d_expert_pool_);  d_expert_pool_ = nullptr; }
    if (h_expert_stage_) { cudaFreeHost(h_expert_stage_); h_expert_stage_ = nullptr; }
    if (h_ple_emb_pinned_) { cudaFreeHost(h_ple_emb_pinned_); h_ple_emb_pinned_ = nullptr; }
    if (h_exp_ids_)      { cudaFreeHost(h_exp_ids_); h_exp_ids_ = nullptr; }

    expert_slots_.clear();
    lru_list_.clear();
    expert_map_.clear();
    layers_.clear();
    kv_cache_.reset();
    reader_.close();
    tracked_vram_bytes_ = 0;
    loaded_ = false;
}

bool PascalQwen4Engine::upload_tensor(const std::string& name, DevTensor& dst, std::string& err) {
    const BasaltTensor* t = reader_.find_tensor(name);
    if (!t) {
        err = "Missing required tensor: " + name;
        return false;
    }
    std::vector<uint8_t> host_buf;
    if (!reader_.read_tensor(name, host_buf, err)) return false;

    uint32_t eff_type_id = t->type_id;
    // launch_shared_gate_scale_sm61 expects F32 weights; dense.index stores ffn_gate_inp_shexp.weight as BF16
    if (eff_type_id == GGML_BF16 && name.size() >= 25 &&
        name.compare(name.size() - 25, 25, "ffn_gate_inp_shexp.weight") == 0) {
        const size_t n = host_buf.size() / 2;
        std::vector<uint8_t> f32_buf(n * 4);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(host_buf.data());
        uint32_t* out32     = reinterpret_cast<uint32_t*>(f32_buf.data());
        for (size_t i = 0; i < n; ++i) out32[i] = static_cast<uint32_t>(src[i]) << 16;
        host_buf.swap(f32_buf);
        eff_type_id = GGML_F32;
    }

    void* d_ptr = nullptr;
    cudaError_t ce = cudaMalloc(&d_ptr, host_buf.size());
    if (ce != cudaSuccess) {
        err = "cudaMalloc failed for " + name + " (" + std::to_string(host_buf.size()) + " B): " + cudaGetErrorString(ce);
        return false;
    }
    ce = cudaMemcpy(d_ptr, host_buf.data(), host_buf.size(), cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) {
        cudaFree(d_ptr);
        err = "cudaMemcpy failed for " + name + ": " + cudaGetErrorString(ce);
        return false;
    }
    owned_dev_ptrs_.push_back(d_ptr);
    tracked_vram_bytes_ += host_buf.size();
    dst.ptr        = d_ptr;
    dst.scales_ptr = nullptr;
    dst.type_id    = eff_type_id;
    dst.bytes      = host_buf.size();
    dst.ne0        = t->shape.size() >= 1 ? static_cast<int>(t->shape[0]) : 0;
    dst.ne1        = t->shape.size() >= 2 ? static_cast<int>(t->shape[1]) : 1;

    if ((t->type_id == BASALT_ROW_I8 || t->type_id == BASALT_ROW_FP8) && t->scales_bytes > 0) {
        std::vector<uint8_t> sc_buf(static_cast<size_t>(t->scales_bytes));
        if (!reader_.pread_exact(t->scales_file_offset, sc_buf.data(), t->scales_bytes, err)) {
            return false;
        }
        void* d_sc = nullptr;
        ce = cudaMalloc(&d_sc, sc_buf.size());
        if (ce != cudaSuccess) {
            err = "cudaMalloc failed for " + name + " scales (" + std::to_string(sc_buf.size()) + " B): " + cudaGetErrorString(ce);
            return false;
        }
        ce = cudaMemcpy(d_sc, sc_buf.data(), sc_buf.size(), cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) {
            cudaFree(d_sc);
            err = "cudaMemcpy failed for " + name + " scales: " + cudaGetErrorString(ce);
            return false;
        }
        owned_dev_ptrs_.push_back(d_sc);
        tracked_vram_bytes_ += sc_buf.size();
        dst.scales_ptr = static_cast<const float*>(d_sc);
    }
    return true;
}

bool PascalQwen4Engine::load(const std::string& basalt_path, const PascalEngineConfig& cfg, std::string& err) {
    unload();
    cfg_ = cfg;

    if (!reader_.open(basalt_path, err)) return false;
    if (!tokenizer_.load(reader_, err)) return false;

    cudaStream_t st = nullptr;
    if (cudaStreamCreate(&st) != cudaSuccess) {
        err = "cudaStreamCreate failed";
        return false;
    }
    stream_ = static_cast<void*>(st);

    const Qwen4Meta& m = reader_.meta();
    if (cfg_.verbose) {
        printf("[Pascal-sm61] Loading %s\n", basalt_path.c_str());
        printf("[Pascal-sm61] Geometry: layers=%d embd=%d hc=%d experts=%d (top-%d, ff=%d) vocab=%d ple=%s\n",
               m.n_layers, m.n_embd, m.hc, m.n_expert, m.n_expert_used, m.n_ff, m.n_vocab,
               m.has_ple ? "yes" : "no");
    }

    auto alloc_dev = [&](size_t bytes, const char* label) -> void* {
        void* p = nullptr;
        cudaError_t ce = cudaMalloc(&p, bytes);
        if (ce != cudaSuccess) {
            err = std::string("cudaMalloc failed for ") + label + " (" + std::to_string(bytes) + " B): " + cudaGetErrorString(ce);
            return nullptr;
        }
        owned_dev_ptrs_.push_back(p);
        tracked_vram_bytes_ += bytes;
        return p;
    };

    // 1. Upload global tensors
    if (!upload_tensor("token_embd.weight",     tok_embd_,       err)) return false;
    if (!upload_tensor("output.weight",         output_w_,       err)) return false;
    if (!upload_tensor("output_hc_norm.weight", output_hc_norm_, err)) return false;
    if (!upload_tensor("output_hc_down.weight", output_hc_down_, err)) return false;
    if (!upload_tensor("output_hc_up.weight",   output_hc_up_,   err)) return false;

    // 2. Upload PLE weights if present
    if (m.has_ple) {
        const BasaltTensor* ple_tbl = reader_.find_tensor("per_layer_token_embd.weight");
        if (!ple_tbl) {
            err = "PLE enabled in meta, but per_layer_token_embd.weight missing";
            return false;
        }
        ple_table_file_off_ = ple_tbl->file_offset;
        std::string pfx = "blk." + std::to_string(m.ple_layer) + ".";
        if (!upload_tensor(pfx + "ple_key.weight",        ple_key_,        err)) return false;
        if (!upload_tensor(pfx + "ple_value.weight",      ple_value_,      err)) return false;
        if (!upload_tensor(pfx + "ple_norm_key.weight",   ple_norm_key_,   err)) return false;
        if (!upload_tensor(pfx + "ple_norm_query.weight", ple_norm_query_, err)) return false;
        if (!upload_tensor(pfx + "ple_norm_conv.weight",  ple_norm_conv_,  err)) return false;
        if (!upload_tensor(pfx + "ple_conv1d.weight",     ple_conv1d_,     err)) return false;

        if (cudaHostAlloc(&h_ple_emb_pinned_, static_cast<size_t>(m.n_embd) * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            err = "cudaHostAlloc failed for PLE emb";
            return false;
        }
        d_ple_emb_  = static_cast<float*>(alloc_dev(static_cast<size_t>(m.n_embd) * sizeof(float), "d_ple_emb"));
        d_ple_hist_ = static_cast<float*>(alloc_dev(static_cast<size_t>(m.hc * m.n_embd) * 9 * sizeof(float), "d_ple_hist"));
        if (!d_ple_emb_ || !d_ple_hist_) return false;
    }

    // 3. Upload per-layer dense trunk (all 40 layers -> ~1.64 GiB)
    layers_.resize(static_cast<size_t>(m.n_layers));
    d_gdn_state_.assign(static_cast<size_t>(m.n_layers), nullptr);
    d_gdn_conv_state_.assign(static_cast<size_t>(m.n_layers), nullptr);
    n_qsa_layers_ = 0;

    for (int l = 0; l < m.n_layers; ++l) {
        LayerWeights& lw = layers_[static_cast<size_t>(l)];
        lw.is_qsa = ((l % m.qsa_interval) == (m.qsa_interval - 1));
        std::string pfx = "blk." + std::to_string(l) + ".";

        if (!upload_tensor(pfx + "hc_attn_norm.weight",   lw.hc_attn_norm,   err)) return false;
        if (!upload_tensor(pfx + "hc_attn_down.weight",   lw.hc_attn_down,   err)) return false;
        if (!upload_tensor(pfx + "hc_attn_up.weight",     lw.hc_attn_up,     err)) return false;
        if (!upload_tensor(pfx + "hc_attn_inject.weight", lw.hc_attn_inject, err)) return false;
        if (!upload_tensor(pfx + "hc_ffn_norm.weight",    lw.hc_ffn_norm,    err)) return false;
        if (!upload_tensor(pfx + "hc_ffn_down.weight",    lw.hc_ffn_down,    err)) return false;
        if (!upload_tensor(pfx + "hc_ffn_up.weight",      lw.hc_ffn_up,      err)) return false;
        if (!upload_tensor(pfx + "hc_ffn_inject.weight",  lw.hc_ffn_inject,  err)) return false;

        if (lw.is_qsa) {
            ++n_qsa_layers_;
            if (!upload_tensor(pfx + "attn_q.weight",      lw.attn_q,      err)) return false;
            if (!upload_tensor(pfx + "attn_k.weight",      lw.attn_k,      err)) return false;
            if (!upload_tensor(pfx + "attn_v.weight",      lw.attn_v,      err)) return false;
            if (!upload_tensor(pfx + "attn_output.weight", lw.attn_output, err)) return false;
            if (!upload_tensor(pfx + "attn_q_norm.weight", lw.attn_q_norm, err)) return false;
            if (!upload_tensor(pfx + "attn_k_norm.weight", lw.attn_k_norm, err)) return false;
        } else {
            if (!upload_tensor(pfx + "attn_qkv.weight",    lw.attn_qkv,    err)) return false;
            if (!upload_tensor(pfx + "attn_gate.weight",   lw.attn_gate,   err)) return false;
            if (!upload_tensor(pfx + "ssm_out.weight",     lw.ssm_out,     err)) return false;
            if (!upload_tensor(pfx + "ssm_alpha.weight",   lw.ssm_alpha,   err)) return false;
            if (!upload_tensor(pfx + "ssm_beta.weight",    lw.ssm_beta,    err)) return false;
            if (!upload_tensor(pfx + "ssm_conv1d.weight",  lw.ssm_conv1d,  err)) return false;
            if (!upload_tensor(pfx + "ssm_dt.bias",        lw.ssm_dt_bias, err)) return false;
            if (!upload_tensor(pfx + "ssm_norm.weight",    lw.ssm_norm,    err)) return false;
            if (!upload_tensor(pfx + "ssm_a",              lw.ssm_a,       err)) return false;

            const size_t st_bytes   = static_cast<size_t>(m.ssm_state_size) * m.ssm_v_heads * m.ssm_state_size * sizeof(float);
            const size_t conv_bytes = static_cast<size_t>(m.ssm_conv_ch) * (m.ssm_d_conv - 1) * sizeof(float);
            d_gdn_state_[static_cast<size_t>(l)]      = static_cast<float*>(alloc_dev(st_bytes,   "gdn_state"));
            d_gdn_conv_state_[static_cast<size_t>(l)] = static_cast<float*>(alloc_dev(conv_bytes, "gdn_conv_state"));
            if (!d_gdn_state_[static_cast<size_t>(l)] || !d_gdn_conv_state_[static_cast<size_t>(l)]) return false;
        }

        if (!upload_tensor(pfx + "ffn_gate_inp.weight",       lw.ffn_gate_inp,       err)) return false;
        if (!upload_tensor(pfx + "ffn_gate_inp_shexp.weight", lw.ffn_gate_inp_shexp, err)) return false;
        if (!upload_tensor(pfx + "ffn_gate_shexp.weight",     lw.ffn_gate_shexp,     err)) return false;
        if (!upload_tensor(pfx + "ffn_up_shexp.weight",       lw.ffn_up_shexp,       err)) return false;
        if (!upload_tensor(pfx + "ffn_down_shexp.weight",     lw.ffn_down_shexp,     err)) return false;
    }

    // 4. Allocate SharedKvRadixCache + Paged FP16 KV Pool in VRAM
    const uint64_t kv_elem_per_page = static_cast<uint64_t>(n_qsa_layers_) * cfg_.kv_page_tokens * m.n_head_kv * m.head_dim;
    const uint64_t kv_pool_bytes    = static_cast<uint64_t>(cfg_.kv_vram_pages) * kv_elem_per_page * sizeof(uint16_t);
    d_k_pool_ = static_cast<uint16_t*>(alloc_dev(kv_pool_bytes, "d_k_pool"));
    d_v_pool_ = static_cast<uint16_t*>(alloc_dev(kv_pool_bytes, "d_v_pool"));
    max_page_table_len_ = cfg_.kv_vram_pages + 16;
    d_page_table_ = static_cast<uint32_t*>(alloc_dev(max_page_table_len_ * sizeof(uint32_t), "d_page_table"));
    if (!d_k_pool_ || !d_v_pool_ || !d_page_table_) return false;

    SharedKvConfig kv_cfg;
    kv_cfg.page_tokens      = cfg_.kv_page_tokens;
    kv_cfg.vram_page_budget = (cfg_.kv_vram_pages > 1) ? (cfg_.kv_vram_pages - 1) : 1; // reserve last page for tail scratch
    kv_cfg.ram_page_budget  = cfg_.kv_vram_pages * 4;
    kv_cfg.bytes_per_page   = kv_elem_per_page * sizeof(uint16_t) * 2;
    kv_cache_ = std::make_unique<SharedKvRadixCache>(kv_cfg);

    // 5. Allocate activation scratch buffers
    const int hc_dim = m.hc * m.n_embd;
    auto alloc_f = [&](size_t n, const char* lbl) -> float* {
        return static_cast<float*>(alloc_dev(n * sizeof(float), lbl));
    };
    d_R_          = alloc_f(hc_dim, "d_R");
    d_xn_         = alloc_f(hc_dim, "d_xn");
    d_lo_         = alloc_f(m.hc_lr, "d_lo");
    d_gated_      = alloc_f(hc_dim, "d_gated");
    d_mixed_      = alloc_f(m.n_embd, "d_mixed");
    d_inject_     = alloc_f(m.hc, "d_inject");
    d_block_out_  = alloc_f(m.n_embd, "d_block_out");
    d_qkv_        = alloc_f(m.ssm_conv_ch, "d_qkv");
    d_gdn_h_      = alloc_f(m.ssm_conv_ch, "d_gdn_h");
    d_gdn_alpha_  = alloc_f(m.ssm_v_heads, "d_gdn_alpha");
    d_gdn_beta_   = alloc_f(m.ssm_v_heads, "d_gdn_beta");
    d_gdn_gate_   = alloc_f(m.ssm_v_heads, "d_gdn_gate");
    d_gdn_o_      = alloc_f(m.ssm_val_dim, "d_gdn_o");
    d_gdn_z_      = alloc_f(m.ssm_val_dim, "d_gdn_z");
    d_gdn_y_      = alloc_f(m.ssm_val_dim, "d_gdn_y");
    d_q_full_     = alloc_f(static_cast<size_t>(m.n_head) * 2 * m.head_dim, "d_q_full");
    d_q_cur_      = alloc_f(static_cast<size_t>(m.n_head) * m.head_dim, "d_q_cur");
    d_k_cur_      = alloc_f(static_cast<size_t>(m.n_head_kv) * m.head_dim, "d_k_cur");
    d_v_cur_      = alloc_f(static_cast<size_t>(m.n_head_kv) * m.head_dim, "d_v_cur");
    d_attn_out_   = alloc_f(static_cast<size_t>(m.n_head) * m.head_dim, "d_attn_out");
    d_attn_gated_ = alloc_f(static_cast<size_t>(m.n_head) * m.head_dim, "d_attn_gated");
    d_ple_key_    = alloc_f(hc_dim, "d_ple_key");
    d_ple_val_    = alloc_f(m.n_embd, "d_ple_val");
    d_ple_nk_     = alloc_f(hc_dim, "d_ple_nk");
    d_ple_nq_     = alloc_f(hc_dim, "d_ple_nq");
    d_ple_gate_   = alloc_f(m.hc, "d_ple_gate");
    d_ple_norm_   = alloc_f(hc_dim, "d_ple_norm");
    d_router_log_ = alloc_f(m.n_expert, "d_router_log");
    d_exp_ids_    = static_cast<int32_t*>(alloc_dev(16 * sizeof(int32_t), "d_exp_ids"));
    d_exp_wts_    = alloc_f(16, "d_exp_wts");
    d_sh_gate_    = alloc_f(m.n_ff, "d_sh_gate");
    d_sh_up_      = alloc_f(m.n_ff, "d_sh_up");
    d_sh_out_     = alloc_f(m.n_embd, "d_sh_out");
    d_exp_parts_  = alloc_f(static_cast<size_t>(m.n_expert_used) * m.n_embd, "d_exp_parts");
    d_logits_     = alloc_f(m.n_vocab, "d_logits");
    d_argmax_     = static_cast<int32_t*>(alloc_dev(sizeof(int32_t), "d_argmax"));
    if (!d_argmax_) return false;

    if (cudaHostAlloc(&h_exp_ids_, 16 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
        err = "cudaHostAlloc failed for h_exp_ids";
        return false;
    }

    // 6. Initialize Tier 1 VRAM Expert LRU Cache using remaining free VRAM
    if (!init_expert_cache(err)) return false;

    reset_sequence_state();
    loaded_ = true;

    if (cfg_.verbose) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        printf("[Pascal-sm61] Ready! Allocated VRAM: %.2f / %.2f GiB | Expert LRU slots: %zu (%.2f GiB) | KV pages: %u (%u tok)\n",
               tracked_vram_bytes_ / 1073741824.0, total_b / 1073741824.0,
               expert_slots_.size(),
               (expert_slots_.size() * expert_slot_bytes_) / 1073741824.0,
               cfg_.kv_vram_pages, cfg_.kv_vram_pages * cfg_.kv_page_tokens);
    }
    return true;
}

bool PascalQwen4Engine::init_expert_cache(std::string& err) {
    const auto& els = reader_.expert_layers();
    if (els.empty()) {
        err = "No experts.layout loaded";
        return false;
    }
    expert_slot_bytes_ = 0;
    for (const auto& el : els) {
        expert_slot_bytes_ = std::max(expert_slot_bytes_, el.blob_bytes);
    }
    // Align slot stride to 256 bytes
    expert_slot_bytes_ = (expert_slot_bytes_ + 255ULL) & ~255ULL;

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const size_t reserve_b = static_cast<size_t>(cfg_.vram_reserve_mib) * 1024ULL * 1024ULL;
    size_t budget_b = (free_b > reserve_b) ? (free_b - reserve_b) : (256ULL << 20);

    size_t n_slots = budget_b / expert_slot_bytes_;
    if (cfg_.max_expert_slots > 0 && n_slots > cfg_.max_expert_slots) {
        n_slots = cfg_.max_expert_slots;
    }
    if (n_slots < 16) n_slots = 16;

    // Try allocating expert pool; back off gently if WDDM rejects peak allocation
    while (n_slots >= 16) {
        cudaError_t ce = cudaMalloc(&d_expert_pool_, n_slots * expert_slot_bytes_);
        if (ce == cudaSuccess) break;
        n_slots = (n_slots * 3) / 4;
    }
    if (!d_expert_pool_) {
        err = "Failed to allocate Tier 1 VRAM Expert LRU pool";
        return false;
    }
    tracked_vram_bytes_ += n_slots * expert_slot_bytes_;

    if (cudaHostAlloc(&h_expert_stage_, static_cast<size_t>(kExpertStageSlots) * expert_slot_bytes_, cudaHostAllocDefault) != cudaSuccess) {
        err = "cudaHostAlloc failed for expert staging buffer";
        return false;
    }

    expert_slots_.resize(n_slots);
    lru_list_.clear();
    expert_map_.clear();
    for (size_t i = 0; i < n_slots; ++i) {
        expert_slots_[i].layer     = -1;
        expert_slots_[i].expert_id = -1;
        expert_slots_[i].d_ptr     = d_expert_pool_ + i * expert_slot_bytes_;
        lru_list_.push_back(static_cast<int>(i));
    }
    return true;
}

bool PascalQwen4Engine::ensure_expert_resident(int layer, int expert_id, int stage_slot, uint8_t*& d_blob_out, float nvfp4_scales_out[3], std::string& err) {
    const uint64_t key = (static_cast<uint64_t>(layer) << 32) | static_cast<uint32_t>(expert_id);
    auto it = expert_map_.find(key);
    if (it != expert_map_.end()) {
        // Cache HIT! Move to MRU front
        ++expert_hits_;
        int slot_id = it->second.first;
        lru_list_.splice(lru_list_.begin(), lru_list_, it->second.second);
        const ExpertSlot& sl = expert_slots_[static_cast<size_t>(slot_id)];
        d_blob_out = sl.d_ptr;
        nvfp4_scales_out[0] = sl.nvfp4_scales[0];
        nvfp4_scales_out[1] = sl.nvfp4_scales[1];
        nvfp4_scales_out[2] = sl.nvfp4_scales[2];
        return true;
    }

    // Cache MISS -> evict LRU back slot
    ++expert_misses_;
    int slot_id = lru_list_.back();
    lru_list_.pop_back();
    ExpertSlot& sl = expert_slots_[static_cast<size_t>(slot_id)];
    if (sl.layer >= 0) {
        uint64_t old_key = (static_cast<uint64_t>(sl.layer) << 32) | static_cast<uint32_t>(sl.expert_id);
        expert_map_.erase(old_key);
    }

    uint8_t* stage_ptr = h_expert_stage_ + static_cast<size_t>(stage_slot % kExpertStageSlots) * expert_slot_bytes_;
    const uint64_t f_off   = reader_.expert_file_offset(layer, expert_id);
    const uint64_t f_bytes = reader_.expert_blob_bytes(layer);
    if (!reader_.pread_exact(f_off, stage_ptr, f_bytes, err)) return false;

    sl.nvfp4_scales[0] = 1.0f;
    sl.nvfp4_scales[1] = 1.0f;
    sl.nvfp4_scales[2] = 1.0f;
    const Qwen4Meta& m = reader_.meta();
    const ExpertLayerLayout& el = reader_.expert_layers()[static_cast<size_t>(layer)];
    if (el.gu_type == GGML_NVFP4 || el.d_type == GGML_NVFP4) {
        const uint64_t gu_bytes   = static_cast<uint64_t>(m.n_ff) * row_bytes_for_type(el.gu_type, m.n_embd);
        const uint64_t down_bytes = static_cast<uint64_t>(m.n_embd) * row_bytes_for_type(el.d_type, m.n_ff);
        const uint64_t tail_off   = 2 * gu_bytes + down_bytes;
        if (f_bytes >= tail_off + 12) {
            std::memcpy(sl.nvfp4_scales, stage_ptr + tail_off, 12);
        }
    }

    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    cudaError_t ce = cudaMemcpyAsync(sl.d_ptr, stage_ptr, f_bytes, cudaMemcpyHostToDevice, st);
    if (ce != cudaSuccess) {
        err = std::string("expert H2D DMA failed: ") + cudaGetErrorString(ce);
        return false;
    }
    // No cudaStreamSynchronize here: each expert in the layer has its own pinned stage_slot,
    // and the next layer's router sync guarantees all H2D copies completed before reuse!

    sl.layer     = layer;
    sl.expert_id = expert_id;
    lru_list_.push_front(slot_id);
    expert_map_[key] = {slot_id, lru_list_.begin()};
    d_blob_out = sl.d_ptr;
    nvfp4_scales_out[0] = sl.nvfp4_scales[0];
    nvfp4_scales_out[1] = sl.nvfp4_scales[1];
    nvfp4_scales_out[2] = sl.nvfp4_scales[2];
    return true;
}

void PascalQwen4Engine::reset_sequence_state() {
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    const Qwen4Meta& m = reader_.meta();
    const size_t st_bytes   = static_cast<size_t>(m.ssm_state_size) * m.ssm_v_heads * m.ssm_state_size * sizeof(float);
    const size_t conv_bytes = static_cast<size_t>(m.ssm_conv_ch) * (m.ssm_d_conv - 1) * sizeof(float);
    for (int l = 0; l < m.n_layers; ++l) {
        if (d_gdn_state_[static_cast<size_t>(l)]) {
            cudaMemsetAsync(d_gdn_state_[static_cast<size_t>(l)], 0, st_bytes, st);
            cudaMemsetAsync(d_gdn_conv_state_[static_cast<size_t>(l)], 0, conv_bytes, st);
        }
    }
    if (d_ple_hist_) {
        cudaMemsetAsync(d_ple_hist_, 0, static_cast<size_t>(m.hc * m.n_embd) * 9 * sizeof(float), st);
    }
    ple_prev_[0] = -1;
    ple_prev_[1] = -1;
    cudaStreamSynchronize(st);
}

bool PascalQwen4Engine::prepare_ple_token(int32_t token_id, std::string& err) {
    const Qwen4Meta& m = reader_.meta();
    if (!m.has_ple) return true;

    // Exact Qwen4 ngram_rows hash (NGRAM_SIZE = 3, HEADS_PER_NGRAM = 8, PLE_N_HEADS = 16)
    int64_t ctx[3];
    ctx[0] = token_id;
    bool cut = false;
    for (int s = 1; s < 3; ++s) {
        int32_t t = cut ? -1 : ple_prev_[2 - s]; // ple_prev_ is oldest-first: [t-2, t-1]
        cut = cut || t < 0 || t == m.ple_eos;
        ctx[s] = cut ? m.ple_eos : t;
    }

    uint32_t rows[16];
    for (int n = 2; n <= 3; ++n) {
        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * m.ple_mult[0];
        for (int j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * m.ple_mult[j];
        int base = (n - 2) * 8;
        for (int g = 0; g < 8; ++g) {
            int h = base + g;
            rows[h] = static_cast<uint32_t>(mixed % m.ple_vocab[h] + m.ple_offset[h]);
        }
    }

    // Advance prev window (oldest first)
    ple_prev_[0] = ple_prev_[1];
    ple_prev_[1] = token_id;

    // Read 16 IQ4_NL rows (each 128 floats = 4 blocks * 18 bytes = 72 bytes)
    const uint64_t row_bytes = static_cast<uint64_t>(m.ple_dim / 32) * 18;
    uint8_t raw[128];
    for (int h = 0; h < 16; ++h) {
        uint64_t off = ple_table_file_off_ + static_cast<uint64_t>(rows[h]) * row_bytes;
        if (!reader_.pread_exact(off, raw, row_bytes, err)) return false;
        host_dequant_iq4nl_row(raw, h_ple_emb_pinned_ + h * m.ple_dim, m.ple_dim);
    }

    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    cudaError_t ce = cudaMemcpyAsync(d_ple_emb_, h_ple_emb_pinned_,
                                     static_cast<size_t>(m.n_embd) * sizeof(float),
                                     cudaMemcpyHostToDevice, st);
    if (ce != cudaSuccess) {
        err = std::string("PLE upload failed: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool PascalQwen4Engine::forward_token(int32_t token_id, int pos,
                                      const std::vector<uint32_t>& page_table,
                                      bool compute_logits,
                                      std::string& err) {
    if (!loaded_) { err = "Engine not loaded"; return false; }
    const Qwen4Meta& m = reader_.meta();
    const int hc_dim   = m.hc * m.n_embd;
    cudaStream_t st    = static_cast<cudaStream_t>(stream_);

    const int cur_page_idx = pos / static_cast<int>(cfg_.kv_page_tokens);
    const int slot_in_page = pos % static_cast<int>(cfg_.kv_page_tokens);
    if (cur_page_idx >= static_cast<int>(page_table.size())) {
        err = "page_table too short for pos=" + std::to_string(pos);
        return false;
    }
    const uint32_t cur_phys_page = page_table[static_cast<size_t>(cur_page_idx)];

    // Upload active page table to GPU
    cudaMemcpyAsync(d_page_table_, page_table.data(),
                    page_table.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, st);

    // 0. Stage PLE n-gram rows on host & upload
    if (m.has_ple) {
        if (!prepare_ple_token(token_id, err)) return false;
    }

    // 1. Embedding gather + 4-stream HC broadcast -> d_R_
    launch_embed_broadcast_sm61(tok_embd_.type_id, tok_embd_.ptr, token_id, d_R_, m.n_embd, m.hc, st);

    auto launch_dev_gemv = [&](const DevTensor& w, const float* x, float* y, int M, int K) {
        if (w.type_id == BASALT_ROW_I8) {
            launch_gemv_row_i8_sm61(static_cast<const int8_t*>(w.ptr), w.scales_ptr, x, y, M, K, st);
        } else if (w.type_id == BASALT_ROW_FP8) {
            launch_gemv_row_fp8_sm61(static_cast<const uint8_t*>(w.ptr),
                                     reinterpret_cast<const uint16_t*>(w.scales_ptr), x, y, M, K, st);
        } else {
            launch_gemv_sm61(w.type_id, w.ptr, x, y, M, K, st);
        }
    };

    auto run_gr_read = [&](const DevTensor& w_norm, const DevTensor& w_down,
                           const DevTensor& w_up, const DevTensor* w_inject) {
        launch_weighted_rmsnorm_sm61(d_R_, static_cast<const float*>(w_norm.ptr), d_xn_,
                                     m.n_embd, m.hc, m.rms_eps, true, st);
        launch_dev_gemv(w_down, d_xn_, d_lo_, m.hc_lr, hc_dim);
        launch_gr_down_silu_sm61(d_lo_, m.hc_lr, m.hc, st);
        launch_dev_gemv(w_up, d_lo_, d_gated_, hc_dim, m.hc_lr);
        launch_gr_pre_gated_sm61(d_xn_, d_gated_, d_mixed_, m.n_embd, m.hc, st);
        if (w_inject) {
            launch_dev_gemv(*w_inject, d_xn_, d_inject_, m.hc, hc_dim);
        }
    };

    // 2. Run all 40 layers
    int qsa_idx = 0;
    for (int l = 0; l < m.n_layers; ++l) {
        const LayerWeights& lw = layers_[static_cast<size_t>(l)];

        // PLE block at Layer 1 (before Layer 1's gr_read)
        if (m.has_ple && l == m.ple_layer) {
            launch_dev_gemv(ple_key_,   d_ple_emb_, d_ple_key_, hc_dim,   m.n_embd);
            launch_dev_gemv(ple_value_, d_ple_emb_, d_ple_val_, m.n_embd, m.n_embd);
            launch_weighted_rmsnorm_sm61(d_ple_key_, static_cast<const float*>(ple_norm_key_.ptr),   d_ple_nk_, m.n_embd, m.hc, m.rms_eps, true, st);
            launch_weighted_rmsnorm_sm61(d_R_,       static_cast<const float*>(ple_norm_query_.ptr), d_ple_nq_, m.n_embd, m.hc, m.rms_eps, true, st);
            launch_ple_gate_sm61(d_ple_nk_, d_ple_nq_, d_ple_gate_, m.n_embd, m.hc, st);
            launch_ple_broadcast_sm61(d_ple_val_, d_ple_gate_, d_gated_, m.n_embd, m.hc, st);
            launch_weighted_rmsnorm_sm61(d_gated_, static_cast<const float*>(ple_norm_conv_.ptr), d_ple_norm_, m.n_embd, m.hc, m.rms_eps, true, st);
            launch_ple_conv_residual_sm61(d_ple_hist_, d_ple_norm_, static_cast<const uint16_t*>(ple_conv1d_.ptr),
                                          d_R_, d_gated_, d_R_, hc_dim, st);
            launch_ple_history_advance_sm61(d_ple_hist_, d_ple_norm_, hc_dim, st);
        }

        // --- Half 1: Mixer (GDN or QSA) ---
        run_gr_read(lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, &lw.hc_attn_inject);

        if (!lw.is_qsa) {
            // GDN Linear Attention
            launch_dev_gemv(lw.attn_qkv, d_mixed_, d_qkv_, m.ssm_conv_ch, m.n_embd);
            launch_gdn_conv_silu_sm61(d_gdn_conv_state_[static_cast<size_t>(l)], d_qkv_,
                                      static_cast<const float*>(lw.ssm_conv1d.ptr), d_gdn_h_, m.ssm_conv_ch, st);
            const int qk_dim = m.ssm_k_heads * m.ssm_state_size;
            launch_gdn_l2_norm_sm61(d_gdn_h_,          m.ssm_k_heads, m.ssm_state_size, m.rms_eps, st);
            launch_gdn_l2_norm_sm61(d_gdn_h_ + qk_dim, m.ssm_k_heads, m.ssm_state_size, m.rms_eps, st);

            launch_dev_gemv(lw.ssm_alpha, d_mixed_, d_gdn_alpha_, m.ssm_v_heads, m.n_embd);
            launch_dev_gemv(lw.ssm_beta,  d_mixed_, d_gdn_beta_,  m.ssm_v_heads, m.n_embd);
            launch_gdn_beta_gate_sm61(d_gdn_alpha_, d_gdn_beta_,
                                      static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                      static_cast<const float*>(lw.ssm_a.ptr),
                                      d_gdn_gate_, m.ssm_v_heads, st);

            launch_gdn_step_sm61(d_gdn_state_[static_cast<size_t>(l)],
                                 d_gdn_h_, d_gdn_h_ + qk_dim, d_gdn_h_ + 2 * qk_dim,
                                 d_gdn_gate_, d_gdn_beta_, d_gdn_o_,
                                 m.ssm_k_heads, m.ssm_v_heads, st);

            launch_dev_gemv(lw.attn_gate, d_mixed_, d_gdn_z_, m.ssm_val_dim, m.n_embd);
            launch_gdn_out_norm_sm61(d_gdn_o_, d_gdn_z_, static_cast<const float*>(lw.ssm_norm.ptr),
                                     d_gdn_y_, m.ssm_v_heads, m.ssm_state_size, m.rms_eps, st);
            launch_dev_gemv(lw.ssm_out, d_gdn_y_, d_block_out_, m.n_embd, m.ssm_val_dim);
        } else {
            // QSA Full GQA Attention with SharedKvRadixCache Paged KV
            const int kv_dim = m.n_head_kv * m.head_dim;
            const int q_dim  = m.n_head * m.head_dim;

            launch_dev_gemv(lw.attn_k, d_mixed_, d_k_cur_, kv_dim, m.n_embd);
            launch_dev_gemv(lw.attn_v, d_mixed_, d_v_cur_, kv_dim, m.n_embd);
            launch_weighted_rmsnorm_sm61(d_k_cur_, static_cast<const float*>(lw.attn_k_norm.ptr), d_k_cur_,
                                         m.head_dim, m.n_head_kv, m.rms_eps, false, st);
            launch_rope_sm61(d_k_cur_, m.n_head_kv, m.head_dim, m.n_rot, pos, m.rope_base, st);

            launch_paged_kv_append_sm61(d_k_pool_, d_v_pool_, d_k_cur_, d_v_cur_,
                                        static_cast<int>(cur_phys_page), qsa_idx, n_qsa_layers_,
                                        slot_in_page, static_cast<int>(cfg_.kv_page_tokens),
                                        m.n_head_kv, m.head_dim, st);

            launch_dev_gemv(lw.attn_q, d_mixed_, d_q_full_, 2 * q_dim, m.n_embd);
            launch_qsa_split_q_sm61(d_q_full_, d_q_cur_, m.n_head, m.head_dim, st);
            launch_weighted_rmsnorm_sm61(d_q_cur_, static_cast<const float*>(lw.attn_q_norm.ptr), d_q_cur_,
                                         m.head_dim, m.n_head, m.rms_eps, false, st);
            launch_rope_sm61(d_q_cur_, m.n_head, m.head_dim, m.n_rot, pos, m.rope_base, st);

            launch_paged_gqa_attn_sm61(d_q_cur_, d_k_pool_, d_v_pool_, d_page_table_,
                                       pos + 1, static_cast<int>(cfg_.kv_page_tokens),
                                       qsa_idx, n_qsa_layers_, m.n_head, m.n_head_kv, m.head_dim,
                                       d_attn_out_, st);
            launch_qsa_gate_apply_sm61(d_attn_out_, d_q_full_, d_attn_gated_, m.n_head, m.head_dim, st);
            launch_dev_gemv(lw.attn_output, d_attn_gated_, d_block_out_, m.n_embd, q_dim);
            ++qsa_idx;
        }

        launch_gr_post_sm61(d_R_, d_block_out_, d_inject_, d_R_, m.n_embd, m.hc, st);

        // --- Half 2: MoE FFN ---
        run_gr_read(lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, &lw.hc_ffn_inject);

        // Router
        launch_dev_gemv(lw.ffn_gate_inp, d_mixed_, d_router_log_, m.n_expert, m.n_embd);
        launch_router_topk_sm61(d_router_log_, d_exp_ids_, d_exp_wts_, m.n_expert, m.n_expert_used, m.norm_topk, st);
        cudaMemcpyAsync(h_exp_ids_, d_exp_ids_, static_cast<size_t>(m.n_expert_used) * sizeof(int32_t), cudaMemcpyDeviceToHost, st);

        // Shared expert (overlaps with router D2H)
        launch_dev_gemv(lw.ffn_gate_shexp, d_mixed_, d_sh_gate_, m.n_ff, m.n_embd);
        launch_dev_gemv(lw.ffn_up_shexp,   d_mixed_, d_sh_up_,   m.n_ff, m.n_embd);
        launch_swiglu_sm61(d_sh_gate_, d_sh_up_, d_sh_gate_, m.n_ff, st);
        launch_dev_gemv(lw.ffn_down_shexp, d_sh_gate_, d_sh_out_, m.n_embd, m.n_ff);
        launch_shared_gate_scale_sm61(d_mixed_, static_cast<const float*>(lw.ffn_gate_inp_shexp.ptr), d_sh_out_, m.n_embd, st);

        // Sync to read the 8 routed expert IDs
        cudaStreamSynchronize(st);

        // Run 8 routed experts via Tier 1 VRAM LRU Cache
        const ExpertLayerLayout& el = reader_.expert_layers()[static_cast<size_t>(l)];
        const uint64_t up_off   = static_cast<uint64_t>(m.n_ff) * row_bytes_for_type(el.gu_type, m.n_embd);
        const uint64_t down_off = up_off * 2;

        for (int k = 0; k < m.n_expert_used; ++k) {
            uint8_t* d_blob = nullptr;
            float exp_scales[3] = {1.0f, 1.0f, 1.0f};
            if (!ensure_expert_resident(l, h_exp_ids_[k], k, d_blob, exp_scales, err)) return false;

            const uint8_t* d_w_gate = d_blob;
            const uint8_t* d_w_up   = d_blob + up_off;
            const uint8_t* d_w_down = d_blob + down_off;
            float* d_part = d_exp_parts_ + static_cast<size_t>(k) * m.n_embd;

            launch_gemv_sm61(static_cast<uint32_t>(el.gu_type), d_w_gate, d_mixed_, d_sh_gate_, m.n_ff, m.n_embd, st, exp_scales[0]);
            launch_gemv_sm61(static_cast<uint32_t>(el.gu_type), d_w_up,   d_mixed_, d_sh_up_,   m.n_ff, m.n_embd, st, exp_scales[1]);
            launch_swiglu_sm61(d_sh_gate_, d_sh_up_, d_sh_gate_, m.n_ff, st);
            launch_gemv_sm61(static_cast<uint32_t>(el.d_type),  d_w_down, d_sh_gate_, d_part,   m.n_embd, m.n_ff, st, exp_scales[2]);
        }

        launch_moe_combine_sm61(d_exp_parts_, d_exp_wts_, d_sh_out_, d_block_out_, m.n_embd, m.n_expert_used, st);
        launch_gr_post_sm61(d_R_, d_block_out_, d_inject_, d_R_, m.n_embd, m.hc, st);
    }

    // 3. LM Head (only when requested, e.g. last prompt token & every decode token)
    if (compute_logits) {
        run_gr_read(output_hc_norm_, output_hc_down_, output_hc_up_, nullptr);
        launch_dev_gemv(output_w_, d_mixed_, d_logits_, m.n_vocab, m.n_embd);
    }

    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("CUDA kernel error in forward_token: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

int32_t PascalQwen4Engine::sample_next(const SamplingParams& sp) {
    const Qwen4Meta& m = reader_.meta();
    cudaStream_t st = static_cast<cudaStream_t>(stream_);

    if (sp.temperature <= 1e-5f) {
        launch_argmax_sm61(d_logits_, d_argmax_, m.n_vocab, st);
        int32_t best = 0;
        cudaMemcpyAsync(&best, d_argmax_, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        return best;
    }

    // Top-K / Top-P temperature sampling on host
    std::vector<float> logits(static_cast<size_t>(m.n_vocab));
    cudaMemcpyAsync(logits.data(), d_logits_, logits.size() * sizeof(float), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);

    int k = std::min(std::max(sp.top_k, 1), m.n_vocab);
    std::vector<int32_t> idx(static_cast<size_t>(m.n_vocab));
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });

    float max_l = logits[idx[0]];
    std::vector<float> probs(static_cast<size_t>(k));
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp((logits[idx[i]] - max_l) / sp.temperature);
        sum += probs[i];
    }
    for (float& p : probs) p /= sum;

    // Top-P cutoff
    float cum = 0.0f;
    int cut = k;
    for (int i = 0; i < k; ++i) {
        cum += probs[i];
        if (cum >= sp.top_p) { cut = i + 1; break; }
    }
    probs.resize(static_cast<size_t>(cut));

    static thread_local std::mt19937_64 rng(42);
    std::discrete_distribution<int> dist(probs.begin(), probs.end());
    return idx[static_cast<size_t>(dist(rng))];
}

bool PascalQwen4Engine::generate(const std::vector<int32_t>& prompt_tokens,
                                 const SamplingParams& sp,
                                 std::vector<int32_t>& out_tokens,
                                 PascalRunStats& stats,
                                 std::string& err,
                                 std::function<bool(int32_t, const std::string&)> on_token,
                                 uint64_t swarm_id) {
    out_tokens.clear();
    stats = {};
    if (prompt_tokens.empty()) {
        err = "Empty prompt_tokens";
        return false;
    }

    const uint64_t hits_before = expert_hits_;
    const uint64_t miss_before = expert_misses_;
    reset_sequence_state();

    // Acquire shared radix KV lease for full pages + allocate 1 scratch page for the active tail
    std::vector<int32_t> all_tokens = prompt_tokens;
    KvLease lease = kv_cache_->acquire_and_append(swarm_id, all_tokens.data(), all_tokens.size(), now_ns());
    stats.kv_matched_pages = lease.matched_pages;
    stats.kv_new_pages     = lease.newly_added_pages;

    // Build active page table (full radix pages + scratch tail page if needed)
    std::vector<uint32_t> page_table = lease.phys_page_ids;
    // Reserve the last physical page as a scratch tail page while current page is partially filled
    const uint32_t tail_scratch_page = cfg_.kv_vram_pages - 1;
    auto ensure_page_table_for = [&](int pos) {
        size_t need_pages = static_cast<size_t>(pos / static_cast<int>(cfg_.kv_page_tokens)) + 1;
        while (page_table.size() < need_pages) {
            page_table.push_back(tail_scratch_page);
        }
    };

    // --- Prefill ---
    auto t0 = std::chrono::steady_clock::now();
    stats.prompt_tokens = static_cast<int>(prompt_tokens.size());
    for (int i = 0; i < stats.prompt_tokens; ++i) {
        ensure_page_table_for(i);
        bool want_logits = (i == stats.prompt_tokens - 1);
        if (!forward_token(prompt_tokens[static_cast<size_t>(i)], i, page_table, want_logits, err)) {
            kv_cache_->release_lease(lease, now_ns());
            return false;
        }
    }
    cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));
    auto t1 = std::chrono::steady_clock::now();
    stats.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // --- Decode ---
    auto td0 = std::chrono::steady_clock::now();
    int32_t next_tok = sample_next(sp);
    int cur_pos = stats.prompt_tokens;

    for (int step = 0; step < sp.max_tokens; ++step) {
        out_tokens.push_back(next_tok);
        all_tokens.push_back(next_tok);
        ++stats.generated_tokens;

        std::string piece = tokenizer_.decode_token(next_tok);
        if (on_token && !on_token(next_tok, piece)) break;
        if (tokenizer_.is_stop_token(next_tok)) break;
        if (step + 1 >= sp.max_tokens) break;

        // Extend SharedKvRadixCache when a full page boundary is crossed
        if (all_tokens.size() % cfg_.kv_page_tokens == 0) {
            uint32_t added = kv_cache_->extend_lease(lease, all_tokens.data(), all_tokens.size(), now_ns());
            if (added > 0) {
                const uint32_t committed_phys = lease.phys_page_ids.back();
                const Qwen4Meta& m = reader_.meta();
                const size_t page_elems = static_cast<size_t>(n_qsa_layers_) * cfg_.kv_page_tokens * m.n_head_kv * m.head_dim;
                const size_t page_bytes = page_elems * sizeof(uint16_t);
                cudaStream_t st = static_cast<cudaStream_t>(stream_);
                cudaMemcpyAsync(d_k_pool_ + static_cast<size_t>(committed_phys) * page_elems,
                                d_k_pool_ + static_cast<size_t>(tail_scratch_page) * page_elems,
                                page_bytes, cudaMemcpyDeviceToDevice, st);
                cudaMemcpyAsync(d_v_pool_ + static_cast<size_t>(committed_phys) * page_elems,
                                d_v_pool_ + static_cast<size_t>(tail_scratch_page) * page_elems,
                                page_bytes, cudaMemcpyDeviceToDevice, st);
                page_table = lease.phys_page_ids;
                stats.kv_new_pages += added;
            }
        }

        ensure_page_table_for(cur_pos);
        if (!forward_token(next_tok, cur_pos, page_table, true, err)) {
            kv_cache_->release_lease(lease, now_ns());
            return false;
        }
        next_tok = sample_next(sp);
        ++cur_pos;
    }

    cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));
    auto td1 = std::chrono::steady_clock::now();
    stats.decode_ms        = std::chrono::duration<double, std::milli>(td1 - td0).count();
    stats.expert_vram_hits = expert_hits_ - hits_before;
    stats.expert_vram_miss = expert_misses_ - miss_before;

    kv_cache_->release_lease(lease, now_ns());
    return true;
}

} // namespace basalt::scout::pascal
