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
    if (copy_stream_) {
        cudaStreamSynchronize(static_cast<cudaStream_t>(copy_stream_));
        cudaStreamDestroy(static_cast<cudaStream_t>(copy_stream_));
        copy_stream_ = nullptr;
    }
    for (int i = 0; i < 16; ++i) {
        if (copy_events_[i]) {
            cudaEventDestroy(static_cast<cudaEvent_t>(copy_events_[i]));
            copy_events_[i] = nullptr;
        }
    }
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
    for (int c = 0; c < kMaxMtpK; ++c) {
        d_gdn_state_ckpt_[c].clear();
        d_gdn_conv_ckpt_[c].clear();
        d_ple_hist_ckpt_[c] = nullptr;
    }
    mtp_ready_ = false;

    if (d_expert_pool_)  { cudaFree(d_expert_pool_);  d_expert_pool_ = nullptr; }
    if (h_expert_stage_) { cudaFreeHost(h_expert_stage_); h_expert_stage_ = nullptr; }
    if (h_ple_emb_pinned_) { cudaFreeHost(h_ple_emb_pinned_); h_ple_emb_pinned_ = nullptr; }
    if (h_exp_ids_)      { cudaFreeHost(h_exp_ids_); h_exp_ids_ = nullptr; }
    if (h_exp_ids_b_)    { cudaFreeHost(h_exp_ids_b_); h_exp_ids_b_ = nullptr; }
    if (h_ple_emb_b_pinned_) { cudaFreeHost(h_ple_emb_b_pinned_); h_ple_emb_b_pinned_ = nullptr; }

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
    // launch_shared_gate_scale_sm61 expects F32 weights; dense.index / mtp store shared gate as BF16
    const bool is_sh_gate =
        (name.size() >= 25 && name.compare(name.size() - 25, 25, "ffn_gate_inp_shexp.weight") == 0) ||
        (name == "mtp.mlp.shared_expert_gate.weight");
    if (eff_type_id == GGML_BF16 && is_sh_gate) {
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

    cudaStream_t cst = nullptr;
    if (cudaStreamCreateWithFlags(&cst, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cudaStreamCreateWithFlags(copy_stream) failed";
        return false;
    }
    copy_stream_ = static_cast<void*>(cst);
    for (int i = 0; i < 16; ++i) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            err = "cudaEventCreateWithFlags failed";
            return false;
        }
        copy_events_[i] = static_cast<void*>(ev);
    }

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

    // 4. Allocate SharedKvRadixCache + Paged KV Pool in VRAM (Q4_0 default = 3.55x smaller -> 128k/256k!)
    const uint64_t kv_elem_per_page  = static_cast<uint64_t>(n_qsa_layers_) * cfg_.kv_page_tokens * m.n_head_kv * m.head_dim;
    const uint64_t kv_bytes_per_page = cfg_.kv_q4
        ? (static_cast<uint64_t>(n_qsa_layers_) * cfg_.kv_page_tokens * m.n_head_kv * (m.head_dim / 32) * 18ull)
        : (kv_elem_per_page * sizeof(uint16_t));
    const uint64_t kv_pool_bytes = static_cast<uint64_t>(cfg_.kv_vram_pages) * kv_bytes_per_page;
    d_k_pool_ = nullptr; d_v_pool_ = nullptr;
    d_k_pool_q4_ = nullptr; d_v_pool_q4_ = nullptr;
    if (cfg_.kv_q4) {
        d_k_pool_q4_ = static_cast<uint8_t*>(alloc_dev(kv_pool_bytes, "d_k_pool_q4"));
        d_v_pool_q4_ = static_cast<uint8_t*>(alloc_dev(kv_pool_bytes, "d_v_pool_q4"));
    } else {
        d_k_pool_ = static_cast<uint16_t*>(alloc_dev(kv_pool_bytes, "d_k_pool"));
        d_v_pool_ = static_cast<uint16_t*>(alloc_dev(kv_pool_bytes, "d_v_pool"));
    }
    max_page_table_len_ = cfg_.kv_vram_pages + 16;
    d_page_table_ = static_cast<uint32_t*>(alloc_dev(max_page_table_len_ * sizeof(uint32_t), "d_page_table"));
    if ((cfg_.kv_q4 ? (!d_k_pool_q4_ || !d_v_pool_q4_) : (!d_k_pool_ || !d_v_pool_)) || !d_page_table_) return false;

    SharedKvConfig kv_cfg;
    kv_cfg.page_tokens      = cfg_.kv_page_tokens;
    kv_cfg.vram_page_budget = (cfg_.kv_vram_pages > 1) ? (cfg_.kv_vram_pages - 1) : 1; // reserve last page for tail scratch
    kv_cfg.ram_page_budget  = cfg_.kv_vram_pages * 4;
    kv_cfg.bytes_per_page   = kv_bytes_per_page * 2;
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

    // Batched Prefill / MTP Verification scratch (~11 MiB total)
    const size_t B = static_cast<size_t>(kMaxBatch);
    d_R_b_          = alloc_f(B * hc_dim, "d_R_b");
    d_xn_b_         = alloc_f(B * hc_dim, "d_xn_b");
    d_lo_b_         = alloc_f(B * m.hc_lr, "d_lo_b");
    d_gated_b_      = alloc_f(B * hc_dim, "d_gated_b");
    d_mixed_b_      = alloc_f(B * m.n_embd, "d_mixed_b");
    d_inject_b_     = alloc_f(B * m.hc, "d_inject_b");
    d_block_out_b_  = alloc_f(B * m.n_embd, "d_block_out_b");
    d_qkv_b_        = alloc_f(B * m.ssm_conv_ch, "d_qkv_b");
    d_gdn_alpha_b_  = alloc_f(B * m.ssm_v_heads, "d_gdn_alpha_b");
    d_gdn_beta_b_   = alloc_f(B * m.ssm_v_heads, "d_gdn_beta_b");
    d_gdn_z_b_      = alloc_f(B * m.ssm_val_dim, "d_gdn_z_b");
    d_gdn_y_b_      = alloc_f(B * m.ssm_val_dim, "d_gdn_y_b");
    d_q_full_b_     = alloc_f(B * static_cast<size_t>(m.n_head) * 2 * m.head_dim, "d_q_full_b");
    d_k_cur_b_      = alloc_f(B * static_cast<size_t>(m.n_head_kv) * m.head_dim, "d_k_cur_b");
    d_v_cur_b_      = alloc_f(B * static_cast<size_t>(m.n_head_kv) * m.head_dim, "d_v_cur_b");
    d_attn_gated_b_ = alloc_f(B * static_cast<size_t>(m.n_head) * m.head_dim, "d_attn_gated_b");
    d_ple_emb_b_    = alloc_f(B * m.n_embd, "d_ple_emb_b");
    d_ple_key_b_    = alloc_f(B * hc_dim, "d_ple_key_b");
    d_ple_val_b_    = alloc_f(B * m.n_embd, "d_ple_val_b");
    d_router_log_b_ = alloc_f(B * m.n_expert, "d_router_log_b");
    d_exp_ids_b_    = static_cast<int32_t*>(alloc_dev(B * 16 * sizeof(int32_t), "d_exp_ids_b"));
    d_exp_wts_b_    = alloc_f(B * 16, "d_exp_wts_b");
    d_sh_gate_b_    = alloc_f(B * m.n_ff, "d_sh_gate_b");
    d_sh_up_b_      = alloc_f(B * m.n_ff, "d_sh_up_b");
    d_sh_out_b_     = alloc_f(B * m.n_embd, "d_sh_out_b");
    d_exp_parts_b_  = alloc_f(B * static_cast<size_t>(m.n_expert_used) * m.n_embd, "d_exp_parts_b");
    d_exp_x_pack_   = alloc_f(B * m.n_embd, "d_exp_x_pack");
    d_exp_mid_pack_ = alloc_f(B * m.n_ff, "d_exp_mid_pack");
    d_exp_y_pack_   = alloc_f(B * m.n_embd, "d_exp_y_pack");
    if (!d_exp_y_pack_) return false;
    if (cudaHostAlloc(&h_exp_ids_b_, B * 16 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_ple_emb_b_pinned_, B * m.n_embd * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        err = "cudaHostAlloc failed for batch pinned buffers";
        return false;
    }

    // 5b. Load native 1-layer Qwen4 MTP drafter (if present and enabled)
    mtp_ready_ = false;
    if (cfg_.enable_mtp && reader_.has_mtp()) {
        std::string mtp_err;
        if (load_mtp(mtp_err)) {
            mtp_ready_ = true;
        } else if (cfg_.verbose) {
            printf("[Pascal-sm61] MTP disabled (%s)\n", mtp_err.c_str());
        }
    }

    // 6. Initialize Tier 1 VRAM Expert LRU Cache using remaining free VRAM
    if (!init_expert_cache(err)) return false;

    reset_sequence_state();
    loaded_ = true;

    if (cfg_.verbose) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        printf("[Pascal-sm61] Ready! Allocated VRAM: %.2f / %.2f GiB | Expert LRU slots: %zu (%.2f GiB) | KV(%s): %u pages (%u tok) | MTP: %s\n",
               tracked_vram_bytes_ / 1073741824.0, total_b / 1073741824.0,
               expert_slots_.size(),
               (expert_slots_.size() * expert_slot_bytes_) / 1073741824.0,
               cfg_.kv_q4 ? "Q4_0" : "FP16",
               cfg_.kv_vram_pages, cfg_.kv_vram_pages * cfg_.kv_page_tokens,
               mtp_ready_ ? "ON (256 resident Q2_0 experts)" : "OFF");
    }
    return true;
}

bool PascalQwen4Engine::load_mtp(std::string& err) {
    const Qwen4Meta& m = reader_.meta();
    const int hc_dim = m.hc * m.n_embd;

    const BasaltSection* exp_sec = reader_.mtp_experts_section();
    if (!exp_sec || exp_sec->bytes == 0) {
        err = "mtp/experts section missing";
        return false;
    }
    const uint64_t expected_blob = 3ull * (static_cast<uint64_t>(m.n_embd) * m.n_ff * 18ull / 64ull);
    if (exp_sec->bytes < static_cast<uint64_t>(m.n_expert) * expected_blob) {
        err = "mtp/experts size mismatch";
        return false;
    }
    mtp_expert_blob_bytes_ = expected_blob;

    // Upload all 20 MTP dense + hc_fp8 tensors (~42 MiB)
    auto up = [&](const char* name, DevTensor& dst) -> bool {
        return upload_tensor(name, dst, err);
    };
    if (!up("mtp.pre_fc_norm_embedding.weight", mtp_.pre_fc_norm_emb)) return false;
    if (!up("mtp.pre_fc_norm_hidden.weight",    mtp_.pre_fc_norm_hidden)) return false;
    if (!up("mtp.fc_embedding.weight",          mtp_.fc_embedding)) return false;
    if (!up("mtp.fc_hidden.weight",             mtp_.fc_hidden)) return false;

    if (!up("mtp.attn_hyper_connection.hc_norm.weight",              mtp_.hc_attn_norm)) return false;
    if (!up("mtp.attn_hyper_connection.input_mix_weight_down.weight",mtp_.hc_attn_down)) return false;
    if (!up("mtp.attn_hyper_connection.input_mix_weight_up.weight",  mtp_.hc_attn_up)) return false;
    if (!up("mtp.attn_hyper_connection.block_inject_weight.weight",  mtp_.hc_attn_inject)) return false;

    if (!up("mtp.mlp_hyper_connection.hc_norm.weight",               mtp_.hc_mlp_norm)) return false;
    if (!up("mtp.mlp_hyper_connection.input_mix_weight_down.weight", mtp_.hc_mlp_down)) return false;
    if (!up("mtp.mlp_hyper_connection.input_mix_weight_up.weight",   mtp_.hc_mlp_up)) return false;
    if (!up("mtp.mlp_hyper_connection.block_inject_weight.weight",   mtp_.hc_mlp_inject)) return false;

    if (!up("mtp.hyper_connection_mixer.hc_norm.weight",               mtp_.hc_mixer_norm)) return false;
    if (!up("mtp.hyper_connection_mixer.input_mix_weight_down.weight", mtp_.hc_mixer_down)) return false;
    if (!up("mtp.hyper_connection_mixer.input_mix_weight_up.weight",   mtp_.hc_mixer_up)) return false;

    if (!up("mtp.self_attn.q_proj.weight",  mtp_.attn_q)) return false;
    if (!up("mtp.self_attn.k_proj.weight",  mtp_.attn_k)) return false;
    if (!up("mtp.self_attn.v_proj.weight",  mtp_.attn_v)) return false;
    if (!up("mtp.self_attn.o_proj.weight",  mtp_.attn_o)) return false;
    if (!up("mtp.self_attn.q_norm.weight",  mtp_.attn_q_norm)) return false;
    if (!up("mtp.self_attn.k_norm.weight",  mtp_.attn_k_norm)) return false;

    if (!up("mtp.mlp.gate.weight",                     mtp_.mlp_gate)) return false;
    if (!up("mtp.mlp.shared_expert_gate.weight",       mtp_.mlp_sh_gate_inp)) return false;
    if (!up("mtp.mlp.shared_expert.gate_proj.weight",  mtp_.mlp_sh_gate)) return false;
    if (!up("mtp.mlp.shared_expert.up_proj.weight",    mtp_.mlp_sh_up)) return false;
    if (!up("mtp.mlp.shared_expert.down_proj.weight",  mtp_.mlp_sh_down)) return false;

    auto alloc_dev = [&](size_t bytes, const char* label) -> void* {
        void* p = nullptr;
        cudaError_t ce = cudaMalloc(&p, bytes);
        if (ce != cudaSuccess) {
            err = std::string("MTP cudaMalloc failed for ") + label + ": " + cudaGetErrorString(ce);
            return nullptr;
        }
        owned_dev_ptrs_.push_back(p);
        tracked_vram_bytes_ += bytes;
        return p;
    };
    auto alloc_f = [&](size_t count, const char* label) -> float* {
        return static_cast<float*>(alloc_dev(count * sizeof(float), label));
    };

    // Upload all 256 Q2_0 MTP experts permanently into VRAM (~216 MiB)
    const size_t exp_bytes = static_cast<size_t>(m.n_expert) * static_cast<size_t>(mtp_expert_blob_bytes_);
    d_mtp_experts_ = static_cast<uint8_t*>(alloc_dev(exp_bytes, "d_mtp_experts"));
    if (!d_mtp_experts_) return false;
    std::vector<uint8_t> exp_host(exp_bytes);
    if (!reader_.pread_exact(exp_sec->offset, exp_host.data(), exp_bytes, err)) return false;
    if (cudaMemcpy(d_mtp_experts_, exp_host.data(), exp_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "MTP experts H2D copy failed";
        return false;
    }

    // MTP linear FP16 KV cache (cap at 16,384 tokens = 32 MiB to keep Expert LRU huge)
    mtp_max_ctx_ = std::min<int>(static_cast<int>(cfg_.kv_vram_pages * cfg_.kv_page_tokens), 16384);
    const size_t kv_elems = static_cast<size_t>(mtp_max_ctx_) * m.n_head_kv * m.head_dim;
    d_mtp_k_cache_ = static_cast<uint16_t*>(alloc_dev(kv_elems * sizeof(uint16_t), "d_mtp_k_cache"));
    d_mtp_v_cache_ = static_cast<uint16_t*>(alloc_dev(kv_elems * sizeof(uint16_t), "d_mtp_v_cache"));
    if (!d_mtp_k_cache_ || !d_mtp_v_cache_) return false;

    // MTP scratch + saved main-model R + (K+1)-row verification logits
    const int n_ckpts = std::clamp(cfg_.mtp_draft_k, 1, kMaxMtpK);
    d_mtp_hn_       = alloc_f(hc_dim, "d_mtp_hn");
    d_mtp_h2_       = alloc_f(hc_dim, "d_mtp_h2");
    d_mtp_emb_      = alloc_f(m.n_embd, "d_mtp_emb");
    d_mtp_en_       = alloc_f(m.n_embd, "d_mtp_en");
    d_mtp_e2_       = alloc_f(m.n_embd, "d_mtp_e2");
    d_mtp_R_        = alloc_f(hc_dim, "d_mtp_R");
    d_mtp_R_chain_  = alloc_f(hc_dim, "d_mtp_R_chain");
    d_R_last_       = alloc_f(hc_dim, "d_R_last");
    d_R_prev_chunk_ = alloc_f(hc_dim, "d_R_prev_chunk");
    d_logits_spec_  = alloc_f(static_cast<size_t>(kMaxMtpK + 1) * m.n_vocab, "d_logits_spec");
    if (!d_logits_spec_) return false;

    // GDN + PLE checkpoint buffers for lossless K-step speculative rollback
    for (int c = 0; c < n_ckpts; ++c) {
        d_gdn_state_ckpt_[c].assign(static_cast<size_t>(m.n_layers), nullptr);
        d_gdn_conv_ckpt_[c].assign(static_cast<size_t>(m.n_layers), nullptr);
        for (int l = 0; l < m.n_layers; ++l) {
            if (!layers_[static_cast<size_t>(l)].is_qsa) {
                const size_t state_elems = static_cast<size_t>(m.ssm_state_size) * m.ssm_v_heads * m.ssm_state_size;
                const size_t conv_elems  = static_cast<size_t>(m.ssm_conv_ch) * (m.ssm_d_conv - 1);
                d_gdn_state_ckpt_[c][static_cast<size_t>(l)] = alloc_f(state_elems, "d_gdn_state_ckpt");
                d_gdn_conv_ckpt_[c][static_cast<size_t>(l)]  = alloc_f(conv_elems,  "d_gdn_conv_ckpt");
                if (!d_gdn_state_ckpt_[c][static_cast<size_t>(l)] || !d_gdn_conv_ckpt_[c][static_cast<size_t>(l)]) return false;
            }
        }
        if (m.has_ple) {
            d_ple_hist_ckpt_[c] = alloc_f(static_cast<size_t>(hc_dim) * 9, "d_ple_hist_ckpt");
            if (!d_ple_hist_ckpt_[c]) return false;
        }
    }

    // Optional mtp/draft_vocab (106k subset of 248k vocab -> 2.34x faster MTP LM head!)
    d_mtp_draft_vocab_ = nullptr;
    h_mtp_draft_vocab_.clear();
    mtp_draft_vocab_size_ = 0;
    if (const BasaltSection* dv_sec = reader_.find_section("mtp/draft_vocab");
        dv_sec && dv_sec->bytes >= sizeof(int32_t) && (dv_sec->bytes % sizeof(int32_t) == 0)) {
        const size_t n_dv = static_cast<size_t>(dv_sec->bytes / sizeof(int32_t));
        std::vector<int32_t> tmp(n_dv);
        std::string dv_err;
        if (reader_.pread_exact(dv_sec->offset, tmp.data(), dv_sec->bytes, dv_err)) {
            int32_t* d_dv = static_cast<int32_t*>(alloc_dev(dv_sec->bytes, "d_mtp_draft_vocab"));
            if (d_dv && cudaMemcpy(d_dv, tmp.data(), dv_sec->bytes, cudaMemcpyHostToDevice) == cudaSuccess) {
                d_mtp_draft_vocab_ = d_dv;
                h_mtp_draft_vocab_ = std::move(tmp);
                mtp_draft_vocab_size_ = static_cast<int>(n_dv);
            }
        }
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

bool PascalQwen4Engine::prepare_ple_batch(const int32_t* token_ids, int T, bool save_spec_ckpts, std::string& err) {
    const Qwen4Meta& m = reader_.meta();
    if (!m.has_ple) return true;
    const uint64_t row_bytes = static_cast<uint64_t>(m.ple_dim / 32) * 18;
    uint8_t raw[128];
    for (int t = 0; t < T; ++t) {
        const int32_t token_id = token_ids[t];
        int64_t ctx[3];
        ctx[0] = token_id;
        bool cut = false;
        for (int s = 1; s < 3; ++s) {
            int32_t prev = cut ? -1 : ple_prev_[2 - s];
            cut = cut || prev < 0 || prev == m.ple_eos;
            ctx[s] = cut ? m.ple_eos : prev;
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
        ple_prev_[0] = ple_prev_[1];
        ple_prev_[1] = token_id;
        if (save_spec_ckpts && t < T - 1 && t < kMaxMtpK) {
            ple_prev_ckpt_[t][0] = ple_prev_[0];
            ple_prev_ckpt_[t][1] = ple_prev_[1];
        }
        float* dst_row = h_ple_emb_b_pinned_ + static_cast<size_t>(t) * m.n_embd;
        for (int h = 0; h < 16; ++h) {
            uint64_t off = ple_table_file_off_ + static_cast<uint64_t>(rows[h]) * row_bytes;
            if (!reader_.pread_exact(off, raw, row_bytes, err)) return false;
            host_dequant_iq4nl_row(raw, dst_row + h * m.ple_dim, m.ple_dim);
        }
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    cudaError_t ce = cudaMemcpyAsync(d_ple_emb_b_, h_ple_emb_b_pinned_,
                                     static_cast<size_t>(T) * m.n_embd * sizeof(float),
                                     cudaMemcpyHostToDevice, st);
    if (ce != cudaSuccess) {
        err = std::string("PLE batch upload failed: ") + cudaGetErrorString(ce);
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

            if (cfg_.kv_q4) {
                launch_paged_kv_append_q4_0_sm61(d_k_pool_q4_, d_v_pool_q4_, d_k_cur_, d_v_cur_,
                                                 static_cast<int>(cur_phys_page), qsa_idx, n_qsa_layers_,
                                                 slot_in_page, static_cast<int>(cfg_.kv_page_tokens),
                                                 m.n_head_kv, m.head_dim, st);
            } else {
                launch_paged_kv_append_sm61(d_k_pool_, d_v_pool_, d_k_cur_, d_v_cur_,
                                            static_cast<int>(cur_phys_page), qsa_idx, n_qsa_layers_,
                                            slot_in_page, static_cast<int>(cfg_.kv_page_tokens),
                                            m.n_head_kv, m.head_dim, st);
            }

            launch_dev_gemv(lw.attn_q, d_mixed_, d_q_full_, 2 * q_dim, m.n_embd);
            launch_qsa_split_q_sm61(d_q_full_, d_q_cur_, m.n_head, m.head_dim, st);
            launch_weighted_rmsnorm_sm61(d_q_cur_, static_cast<const float*>(lw.attn_q_norm.ptr), d_q_cur_,
                                         m.head_dim, m.n_head, m.rms_eps, false, st);
            launch_rope_sm61(d_q_cur_, m.n_head, m.head_dim, m.n_rot, pos, m.rope_base, st);

            if (cfg_.kv_q4) {
                launch_paged_gqa_attn_q4_0_sm61(d_q_cur_, d_k_pool_q4_, d_v_pool_q4_, d_page_table_,
                                                pos + 1, static_cast<int>(cfg_.kv_page_tokens),
                                                qsa_idx, n_qsa_layers_, m.n_head, m.n_head_kv, m.head_dim,
                                                d_attn_out_, st);
            } else {
                launch_paged_gqa_attn_sm61(d_q_cur_, d_k_pool_, d_v_pool_, d_page_table_,
                                           pos + 1, static_cast<int>(cfg_.kv_page_tokens),
                                           qsa_idx, n_qsa_layers_, m.n_head, m.n_head_kv, m.head_dim,
                                           d_attn_out_, st);
            }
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

        // Run 8 routed experts via Tier 1 VRAM LRU Cache (HIT-first + overlapped async H2D DMA!)
        const ExpertLayerLayout& el = reader_.expert_layers()[static_cast<size_t>(l)];
        const uint64_t up_off   = static_cast<uint64_t>(m.n_ff) * row_bytes_for_type(el.gu_type, m.n_embd);
        const uint64_t down_off = up_off * 2;
        const uint64_t f_bytes  = reader_.expert_blob_bytes(l);
        cudaStream_t cst = static_cast<cudaStream_t>(copy_stream_);

        struct MissJob {
            int k;
            uint8_t* d_blob;
            float scales[3];
        };
        MissJob misses[16];
        int n_miss = 0;

        // Pass 1: Launch all VRAM cache HIT experts immediately on compute stream `st`
        for (int k = 0; k < m.n_expert_used; ++k) {
            const int eid = h_exp_ids_[k];
            const uint64_t key = (static_cast<uint64_t>(l) << 32) | static_cast<uint32_t>(eid);
            auto it = expert_map_.find(key);
            if (it != expert_map_.end()) {
                ++expert_hits_;
                lru_list_.splice(lru_list_.begin(), lru_list_, it->second.second);
                const ExpertSlot& sl = expert_slots_[static_cast<size_t>(it->second.first)];
                const uint8_t* d_w_gate = sl.d_ptr;
                const uint8_t* d_w_up   = sl.d_ptr + up_off;
                const uint8_t* d_w_down = sl.d_ptr + down_off;
                float* d_part = d_exp_parts_ + static_cast<size_t>(k) * m.n_embd;
                if (el.gu_type == GGML_NVFP4 && m.n_embd <= 2048) {
                    launch_nvfp4_gate_up_swiglu_sm61(d_w_gate, d_w_up, d_mixed_, d_sh_gate_, m.n_ff, m.n_embd,
                                                     sl.nvfp4_scales[0], sl.nvfp4_scales[1], st);
                } else {
                    launch_gemv_sm61(static_cast<uint32_t>(el.gu_type), d_w_gate, d_mixed_, d_sh_gate_, m.n_ff, m.n_embd, st, sl.nvfp4_scales[0]);
                    launch_gemv_sm61(static_cast<uint32_t>(el.gu_type), d_w_up,   d_mixed_, d_sh_up_,   m.n_ff, m.n_embd, st, sl.nvfp4_scales[1]);
                    launch_swiglu_sm61(d_sh_gate_, d_sh_up_, d_sh_gate_, m.n_ff, st);
                }
                launch_gemv_sm61(static_cast<uint32_t>(el.d_type),  d_w_down, d_sh_gate_, d_part,   m.n_embd, m.n_ff, st, sl.nvfp4_scales[2]);
            } else {
                misses[n_miss++].k = k;
            }
        }

        // Pass 2: While GPU computes HIT experts, memcpy MISS experts from mmap -> pinned staging & DMA on `copy_stream_`
        for (int mi = 0; mi < n_miss; ++mi) {
            const int k = misses[mi].k;
            const int eid = h_exp_ids_[k];
            const uint64_t key = (static_cast<uint64_t>(l) << 32) | static_cast<uint32_t>(eid);
            ++expert_misses_;
            int slot_id = lru_list_.back();
            lru_list_.pop_back();
            ExpertSlot& sl = expert_slots_[static_cast<size_t>(slot_id)];
            if (sl.layer >= 0) {
                uint64_t old_key = (static_cast<uint64_t>(sl.layer) << 32) | static_cast<uint32_t>(sl.expert_id);
                expert_map_.erase(old_key);
            }
            uint8_t* stage_ptr = h_expert_stage_ + static_cast<size_t>(mi % kExpertStageSlots) * expert_slot_bytes_;
            const uint64_t f_off = reader_.expert_file_offset(l, eid);
            if (!reader_.pread_exact(f_off, stage_ptr, f_bytes, err)) return false;

            sl.nvfp4_scales[0] = 1.0f;
            sl.nvfp4_scales[1] = 1.0f;
            sl.nvfp4_scales[2] = 1.0f;
            if (el.gu_type == GGML_NVFP4 || el.d_type == GGML_NVFP4) {
                const uint64_t tail_off = down_off + static_cast<uint64_t>(m.n_embd) * row_bytes_for_type(el.d_type, m.n_ff);
                if (f_bytes >= tail_off + 12) {
                    std::memcpy(sl.nvfp4_scales, stage_ptr + tail_off, 12);
                }
            }
            cudaError_t ce = cudaMemcpyAsync(sl.d_ptr, stage_ptr, f_bytes, cudaMemcpyHostToDevice, cst);
            if (ce != cudaSuccess) {
                err = std::string("expert H2D DMA failed: ") + cudaGetErrorString(ce);
                return false;
            }
            cudaEventRecord(static_cast<cudaEvent_t>(copy_events_[mi]), cst);

            sl.layer     = l;
            sl.expert_id = eid;
            lru_list_.push_front(slot_id);
            expert_map_[key] = {slot_id, lru_list_.begin()};
            misses[mi].d_blob    = sl.d_ptr;
            misses[mi].scales[0] = sl.nvfp4_scales[0];
            misses[mi].scales[1] = sl.nvfp4_scales[1];
            misses[mi].scales[2] = sl.nvfp4_scales[2];
        }

        // Pass 3: Wait per-miss DMA event on `st` and launch each MISS expert
        for (int mi = 0; mi < n_miss; ++mi) {
            cudaStreamWaitEvent(st, static_cast<cudaEvent_t>(copy_events_[mi]), 0);
            const int k = misses[mi].k;
            const uint8_t* d_w_gate = misses[mi].d_blob;
            const uint8_t* d_w_up   = misses[mi].d_blob + up_off;
            const uint8_t* d_w_down = misses[mi].d_blob + down_off;
            float* d_part = d_exp_parts_ + static_cast<size_t>(k) * m.n_embd;
            if (el.gu_type == GGML_NVFP4 && m.n_embd <= 2048) {
                launch_nvfp4_gate_up_swiglu_sm61(d_w_gate, d_w_up, d_mixed_, d_sh_gate_, m.n_ff, m.n_embd,
                                                 misses[mi].scales[0], misses[mi].scales[1], st);
            } else {
                launch_gemv_sm61(static_cast<uint32_t>(el.gu_type), d_w_gate, d_mixed_, d_sh_gate_, m.n_ff, m.n_embd, st, misses[mi].scales[0]);
                launch_gemv_sm61(static_cast<uint32_t>(el.gu_type), d_w_up,   d_mixed_, d_sh_up_,   m.n_ff, m.n_embd, st, misses[mi].scales[1]);
                launch_swiglu_sm61(d_sh_gate_, d_sh_up_, d_sh_gate_, m.n_ff, st);
            }
            launch_gemv_sm61(static_cast<uint32_t>(el.d_type),  d_w_down, d_sh_gate_, d_part,   m.n_embd, m.n_ff, st, misses[mi].scales[2]);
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

bool PascalQwen4Engine::forward_batch(const int32_t* token_ids, int start_pos, int T,
                                      const std::vector<uint32_t>& page_table,
                                      bool compute_last_logits,
                                      std::string& err) {
    return forward_batch_internal(token_ids, start_pos, T, page_table, compute_last_logits, false, false, err);
}

bool PascalQwen4Engine::forward_batch_internal(const int32_t* token_ids, int start_pos, int T,
                                               const std::vector<uint32_t>& page_table,
                                               bool compute_last_logits,
                                               bool compute_all_logits,
                                               bool save_spec_ckpts,
                                               std::string& err) {
    if (!loaded_) { err = "Engine not loaded"; return false; }
    if (T <= 0 || T > kMaxBatch) { err = "forward_batch invalid T"; return false; }
    if (T == 1 && !compute_all_logits && !save_spec_ckpts) {
        return forward_token(token_ids[0], start_pos, page_table, compute_last_logits, err);
    }

    const Qwen4Meta& m = reader_.meta();
    const int hc_dim   = m.hc * m.n_embd;
    cudaStream_t st    = static_cast<cudaStream_t>(stream_);
    cudaStream_t cst   = static_cast<cudaStream_t>(copy_stream_);

    const int last_page_idx = (start_pos + T - 1) / static_cast<int>(cfg_.kv_page_tokens);
    if (last_page_idx >= static_cast<int>(page_table.size())) {
        err = "page_table too short for batch end pos";
        return false;
    }
    cudaMemcpyAsync(d_page_table_, page_table.data(),
                    page_table.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, st);

    // 0. Stage PLE n-gram rows for all T tokens in one upload
    if (m.has_ple) {
        if (!prepare_ple_batch(token_ids, T, save_spec_ckpts, err)) return false;
    }

    // 1. Embed all T tokens -> d_R_b_
    for (int t = 0; t < T; ++t) {
        launch_embed_broadcast_sm61(tok_embd_.type_id, tok_embd_.ptr, token_ids[t],
                                    d_R_b_ + static_cast<size_t>(t) * hc_dim, m.n_embd, m.hc, st);
    }

    auto launch_dev_gemm = [&](const DevTensor& w, const float* X, float* Y, int B_n, int M, int K) {
        if (w.type_id == BASALT_ROW_I8) {
            launch_gemm_row_i8_batch_sm61(static_cast<const int8_t*>(w.ptr), w.scales_ptr, X, Y, B_n, M, K, st);
        } else if (w.type_id == BASALT_ROW_FP8) {
            launch_gemm_row_fp8_batch_sm61(static_cast<const uint8_t*>(w.ptr),
                                           reinterpret_cast<const uint16_t*>(w.scales_ptr), X, Y, B_n, M, K, st);
        } else {
            for (int b = 0; b < B_n; ++b) {
                launch_gemv_sm61(w.type_id, w.ptr, X + static_cast<size_t>(b) * K,
                                 Y + static_cast<size_t>(b) * M, M, K, st);
            }
        }
    };

    auto run_gr_read_batch = [&](const DevTensor& w_norm, const DevTensor& w_down,
                                 const DevTensor& w_up, const DevTensor* w_inject) {
        for (int t = 0; t < T; ++t) {
            launch_weighted_rmsnorm_sm61(d_R_b_ + static_cast<size_t>(t) * hc_dim,
                                         static_cast<const float*>(w_norm.ptr),
                                         d_xn_b_ + static_cast<size_t>(t) * hc_dim,
                                         m.n_embd, m.hc, m.rms_eps, true, st);
        }
        launch_dev_gemm(w_down, d_xn_b_, d_lo_b_, T, m.hc_lr, hc_dim);
        for (int t = 0; t < T; ++t) {
            launch_gr_down_silu_sm61(d_lo_b_ + static_cast<size_t>(t) * m.hc_lr, m.hc_lr, m.hc, st);
        }
        launch_dev_gemm(w_up, d_lo_b_, d_gated_b_, T, hc_dim, m.hc_lr);
        for (int t = 0; t < T; ++t) {
            launch_gr_pre_gated_sm61(d_xn_b_ + static_cast<size_t>(t) * hc_dim,
                                     d_gated_b_ + static_cast<size_t>(t) * hc_dim,
                                     d_mixed_b_ + static_cast<size_t>(t) * m.n_embd,
                                     m.n_embd, m.hc, st);
        }
        if (w_inject) {
            launch_dev_gemm(*w_inject, d_xn_b_, d_inject_b_, T, m.hc, hc_dim);
        }
    };

    // 2. Run all 40 layers batched across T tokens
    int qsa_idx = 0;
    for (int l = 0; l < m.n_layers; ++l) {
        const LayerWeights& lw = layers_[static_cast<size_t>(l)];

        // PLE block at Layer 1
        if (m.has_ple && l == m.ple_layer) {
            launch_dev_gemm(ple_key_,   d_ple_emb_b_, d_ple_key_b_, T, hc_dim,   m.n_embd);
            launch_dev_gemm(ple_value_, d_ple_emb_b_, d_ple_val_b_, T, m.n_embd, m.n_embd);
            for (int t = 0; t < T; ++t) {
                float* d_Rt = d_R_b_ + static_cast<size_t>(t) * hc_dim;
                launch_weighted_rmsnorm_sm61(d_ple_key_b_ + static_cast<size_t>(t) * hc_dim,
                                             static_cast<const float*>(ple_norm_key_.ptr), d_ple_nk_, m.n_embd, m.hc, m.rms_eps, true, st);
                launch_weighted_rmsnorm_sm61(d_Rt, static_cast<const float*>(ple_norm_query_.ptr), d_ple_nq_, m.n_embd, m.hc, m.rms_eps, true, st);
                launch_ple_gate_sm61(d_ple_nk_, d_ple_nq_, d_ple_gate_, m.n_embd, m.hc, st);
                launch_ple_broadcast_sm61(d_ple_val_b_ + static_cast<size_t>(t) * m.n_embd, d_ple_gate_, d_gated_, m.n_embd, m.hc, st);
                launch_weighted_rmsnorm_sm61(d_gated_, static_cast<const float*>(ple_norm_conv_.ptr), d_ple_norm_, m.n_embd, m.hc, m.rms_eps, true, st);
                launch_ple_conv_residual_sm61(d_ple_hist_, d_ple_norm_, static_cast<const uint16_t*>(ple_conv1d_.ptr),
                                              d_Rt, d_gated_, d_Rt, hc_dim, st);
                launch_ple_history_advance_sm61(d_ple_hist_, d_ple_norm_, hc_dim, st);
                if (save_spec_ckpts && t < T - 1 && t < kMaxMtpK && d_ple_hist_ckpt_[t]) {
                    cudaMemcpyAsync(d_ple_hist_ckpt_[t], d_ple_hist_,
                                    static_cast<size_t>(hc_dim) * 9 * sizeof(float),
                                    cudaMemcpyDeviceToDevice, st);
                }
            }
        }

        // --- Half 1: Mixer (GDN or QSA) ---
        run_gr_read_batch(lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, &lw.hc_attn_inject);

        if (!lw.is_qsa) {
            const int qk_dim = m.ssm_k_heads * m.ssm_state_size;
            launch_dev_gemm(lw.attn_qkv,  d_mixed_b_, d_qkv_b_,       T, m.ssm_conv_ch, m.n_embd);
            launch_dev_gemm(lw.ssm_alpha, d_mixed_b_, d_gdn_alpha_b_, T, m.ssm_v_heads, m.n_embd);
            launch_dev_gemm(lw.ssm_beta,  d_mixed_b_, d_gdn_beta_b_,  T, m.ssm_v_heads, m.n_embd);
            launch_dev_gemm(lw.attn_gate, d_mixed_b_, d_gdn_z_b_,     T, m.ssm_val_dim, m.n_embd);
            for (int t = 0; t < T; ++t) {
                launch_gdn_conv_silu_sm61(d_gdn_conv_state_[static_cast<size_t>(l)],
                                          d_qkv_b_ + static_cast<size_t>(t) * m.ssm_conv_ch,
                                          static_cast<const float*>(lw.ssm_conv1d.ptr),
                                          d_gdn_h_, m.ssm_conv_ch, st);
                launch_gdn_l2_norm_sm61(d_gdn_h_,          m.ssm_k_heads, m.ssm_state_size, m.rms_eps, st);
                launch_gdn_l2_norm_sm61(d_gdn_h_ + qk_dim, m.ssm_k_heads, m.ssm_state_size, m.rms_eps, st);
                launch_gdn_beta_gate_sm61(d_gdn_alpha_b_ + static_cast<size_t>(t) * m.ssm_v_heads,
                                          d_gdn_beta_b_  + static_cast<size_t>(t) * m.ssm_v_heads,
                                          static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                          static_cast<const float*>(lw.ssm_a.ptr),
                                          d_gdn_gate_, m.ssm_v_heads, st);
                launch_gdn_step_sm61(d_gdn_state_[static_cast<size_t>(l)],
                                     d_gdn_h_, d_gdn_h_ + qk_dim, d_gdn_h_ + 2 * qk_dim,
                                     d_gdn_gate_, d_gdn_beta_b_ + static_cast<size_t>(t) * m.ssm_v_heads,
                                     d_gdn_o_, m.ssm_k_heads, m.ssm_v_heads, st);
                launch_gdn_out_norm_sm61(d_gdn_o_,
                                         d_gdn_z_b_ + static_cast<size_t>(t) * m.ssm_val_dim,
                                         static_cast<const float*>(lw.ssm_norm.ptr),
                                         d_gdn_y_b_ + static_cast<size_t>(t) * m.ssm_val_dim,
                                         m.ssm_v_heads, m.ssm_state_size, m.rms_eps, st);
                if (save_spec_ckpts && t < T - 1 && t < kMaxMtpK &&
                    l < static_cast<int>(d_gdn_state_ckpt_[t].size()) && d_gdn_state_ckpt_[t][static_cast<size_t>(l)]) {
                    const size_t state_bytes = static_cast<size_t>(m.ssm_state_size) * m.ssm_v_heads * m.ssm_state_size * sizeof(float);
                    const size_t conv_bytes  = static_cast<size_t>(m.ssm_conv_ch) * (m.ssm_d_conv - 1) * sizeof(float);
                    cudaMemcpyAsync(d_gdn_state_ckpt_[t][static_cast<size_t>(l)], d_gdn_state_[static_cast<size_t>(l)],
                                    state_bytes, cudaMemcpyDeviceToDevice, st);
                    cudaMemcpyAsync(d_gdn_conv_ckpt_[t][static_cast<size_t>(l)],  d_gdn_conv_state_[static_cast<size_t>(l)],
                                    conv_bytes,  cudaMemcpyDeviceToDevice, st);
                }
            }
            launch_dev_gemm(lw.ssm_out, d_gdn_y_b_, d_block_out_b_, T, m.n_embd, m.ssm_val_dim);
        } else {
            const int kv_dim = m.n_head_kv * m.head_dim;
            const int q_dim  = m.n_head * m.head_dim;
            launch_dev_gemm(lw.attn_k, d_mixed_b_, d_k_cur_b_,  T, kv_dim,    m.n_embd);
            launch_dev_gemm(lw.attn_v, d_mixed_b_, d_v_cur_b_,  T, kv_dim,    m.n_embd);
            launch_dev_gemm(lw.attn_q, d_mixed_b_, d_q_full_b_, T, 2 * q_dim, m.n_embd);
            for (int t = 0; t < T; ++t) {
                const int pos = start_pos + t;
                const int p_idx = pos / static_cast<int>(cfg_.kv_page_tokens);
                const int p_slot = pos % static_cast<int>(cfg_.kv_page_tokens);
                const uint32_t phys = page_table[static_cast<size_t>(p_idx)];
                float* kt = d_k_cur_b_ + static_cast<size_t>(t) * kv_dim;
                float* vt = d_v_cur_b_ + static_cast<size_t>(t) * kv_dim;
                float* qft = d_q_full_b_ + static_cast<size_t>(t) * (2 * q_dim);
                launch_weighted_rmsnorm_sm61(kt, static_cast<const float*>(lw.attn_k_norm.ptr), kt,
                                             m.head_dim, m.n_head_kv, m.rms_eps, false, st);
                launch_rope_sm61(kt, m.n_head_kv, m.head_dim, m.n_rot, pos, m.rope_base, st);
                if (cfg_.kv_q4) {
                    launch_paged_kv_append_q4_0_sm61(d_k_pool_q4_, d_v_pool_q4_, kt, vt,
                                                     static_cast<int>(phys), qsa_idx, n_qsa_layers_,
                                                     p_slot, static_cast<int>(cfg_.kv_page_tokens),
                                                     m.n_head_kv, m.head_dim, st);
                } else {
                    launch_paged_kv_append_sm61(d_k_pool_, d_v_pool_, kt, vt,
                                                static_cast<int>(phys), qsa_idx, n_qsa_layers_,
                                                p_slot, static_cast<int>(cfg_.kv_page_tokens),
                                                m.n_head_kv, m.head_dim, st);
                }
                launch_qsa_split_q_sm61(qft, d_q_cur_, m.n_head, m.head_dim, st);
                launch_weighted_rmsnorm_sm61(d_q_cur_, static_cast<const float*>(lw.attn_q_norm.ptr), d_q_cur_,
                                             m.head_dim, m.n_head, m.rms_eps, false, st);
                launch_rope_sm61(d_q_cur_, m.n_head, m.head_dim, m.n_rot, pos, m.rope_base, st);
                if (cfg_.kv_q4) {
                    launch_paged_gqa_attn_q4_0_sm61(d_q_cur_, d_k_pool_q4_, d_v_pool_q4_, d_page_table_,
                                                    pos + 1, static_cast<int>(cfg_.kv_page_tokens),
                                                    qsa_idx, n_qsa_layers_, m.n_head, m.n_head_kv, m.head_dim,
                                                    d_attn_out_, st);
                } else {
                    launch_paged_gqa_attn_sm61(d_q_cur_, d_k_pool_, d_v_pool_, d_page_table_,
                                               pos + 1, static_cast<int>(cfg_.kv_page_tokens),
                                               qsa_idx, n_qsa_layers_, m.n_head, m.n_head_kv, m.head_dim,
                                               d_attn_out_, st);
                }
                launch_qsa_gate_apply_sm61(d_attn_out_, qft,
                                           d_attn_gated_b_ + static_cast<size_t>(t) * q_dim,
                                           m.n_head, m.head_dim, st);
            }
            launch_dev_gemm(lw.attn_output, d_attn_gated_b_, d_block_out_b_, T, m.n_embd, q_dim);
            ++qsa_idx;
        }

        for (int t = 0; t < T; ++t) {
            launch_gr_post_sm61(d_R_b_ + static_cast<size_t>(t) * hc_dim,
                                d_block_out_b_ + static_cast<size_t>(t) * m.n_embd,
                                d_inject_b_ + static_cast<size_t>(t) * m.hc,
                                d_R_b_ + static_cast<size_t>(t) * hc_dim, m.n_embd, m.hc, st);
        }

        // --- Half 2: Batched MoE FFN (grouped by unique expert_id!) ---
        run_gr_read_batch(lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, &lw.hc_ffn_inject);

        launch_dev_gemm(lw.ffn_gate_inp, d_mixed_b_, d_router_log_b_, T, m.n_expert, m.n_embd);
        for (int t = 0; t < T; ++t) {
            launch_router_topk_sm61(d_router_log_b_ + static_cast<size_t>(t) * m.n_expert,
                                    d_exp_ids_b_ + static_cast<size_t>(t) * 16,
                                    d_exp_wts_b_ + static_cast<size_t>(t) * 16,
                                    m.n_expert, m.n_expert_used, m.norm_topk, st);
        }
        cudaMemcpyAsync(h_exp_ids_b_, d_exp_ids_b_, static_cast<size_t>(T) * 16 * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, st);

        // Batched shared expert (overlaps with single D2H of all T*8 router IDs)
        launch_dev_gemm(lw.ffn_gate_shexp, d_mixed_b_, d_sh_gate_b_, T, m.n_ff,   m.n_embd);
        launch_dev_gemm(lw.ffn_up_shexp,   d_mixed_b_, d_sh_up_b_,   T, m.n_ff,   m.n_embd);
        for (int t = 0; t < T; ++t) {
            launch_swiglu_sm61(d_sh_gate_b_ + static_cast<size_t>(t) * m.n_ff,
                               d_sh_up_b_   + static_cast<size_t>(t) * m.n_ff,
                               d_sh_gate_b_ + static_cast<size_t>(t) * m.n_ff, m.n_ff, st);
        }
        launch_dev_gemm(lw.ffn_down_shexp, d_sh_gate_b_, d_sh_out_b_, T, m.n_embd, m.n_ff);
        for (int t = 0; t < T; ++t) {
            launch_shared_gate_scale_sm61(d_mixed_b_ + static_cast<size_t>(t) * m.n_embd,
                                          static_cast<const float*>(lw.ffn_gate_inp_shexp.ptr),
                                          d_sh_out_b_ + static_cast<size_t>(t) * m.n_embd, m.n_embd, st);
        }

        // Single sync per layer for all T tokens!
        cudaStreamSynchronize(st);

        // Group all (t, k) assignments by expert_id (0..255)
        std::vector<std::pair<int, int>> by_expert[256];
        std::vector<int> active_eids;
        active_eids.reserve(128);
        for (int t = 0; t < T; ++t) {
            const int32_t* ids = h_exp_ids_b_ + static_cast<size_t>(t) * 16;
            for (int k = 0; k < m.n_expert_used; ++k) {
                int eid = ids[k];
                if (eid >= 0 && eid < 256) {
                    if (by_expert[eid].empty()) active_eids.push_back(eid);
                    by_expert[eid].emplace_back(t, k);
                }
            }
        }

        const ExpertLayerLayout& el = reader_.expert_layers()[static_cast<size_t>(l)];
        const uint64_t up_off   = static_cast<uint64_t>(m.n_ff) * row_bytes_for_type(el.gu_type, m.n_embd);
        const uint64_t down_off = up_off * 2;
        const uint64_t f_bytes  = reader_.expert_blob_bytes(l);

        auto run_expert_group = [&](const uint8_t* d_blob, const float scales[3],
                                    const std::vector<std::pair<int, int>>& grp) {
            const int gn = static_cast<int>(grp.size());
            const uint8_t* d_w_gate = d_blob;
            const uint8_t* d_w_up   = d_blob + up_off;
            const uint8_t* d_w_down = d_blob + down_off;
            if (gn == 1) {
                const int t = grp[0].first, k = grp[0].second;
                const float* xt = d_mixed_b_ + static_cast<size_t>(t) * m.n_embd;
                float* d_part = d_exp_parts_b_ + (static_cast<size_t>(t) * m.n_expert_used + k) * m.n_embd;
                if (el.gu_type == GGML_NVFP4 && m.n_embd <= 2048) {
                    launch_nvfp4_gate_up_swiglu_sm61(d_w_gate, d_w_up, xt, d_sh_gate_, m.n_ff, m.n_embd,
                                                     scales[0], scales[1], st);
                } else {
                    launch_gemv_sm61(static_cast<uint32_t>(el.gu_type), d_w_gate, xt, d_sh_gate_, m.n_ff, m.n_embd, st, scales[0]);
                    launch_gemv_sm61(static_cast<uint32_t>(el.gu_type), d_w_up,   xt, d_sh_up_,   m.n_ff, m.n_embd, st, scales[1]);
                    launch_swiglu_sm61(d_sh_gate_, d_sh_up_, d_sh_gate_, m.n_ff, st);
                }
                launch_gemv_sm61(static_cast<uint32_t>(el.d_type), d_w_down, d_sh_gate_, d_part, m.n_embd, m.n_ff, st, scales[2]);
            } else {
                // Pack gn input rows -> run batched NVFP4 GEMM (reads expert weights ONCE!) -> scatter outputs
                for (int gi = 0; gi < gn; ++gi) {
                    cudaMemcpyAsync(d_exp_x_pack_ + static_cast<size_t>(gi) * m.n_embd,
                                    d_mixed_b_ + static_cast<size_t>(grp[gi].first) * m.n_embd,
                                    static_cast<size_t>(m.n_embd) * sizeof(float), cudaMemcpyDeviceToDevice, st);
                }
                if (el.gu_type == GGML_NVFP4 && el.d_type == GGML_NVFP4) {
                    launch_nvfp4_gate_up_swiglu_batch_sm61(d_w_gate, d_w_up, d_exp_x_pack_, d_exp_mid_pack_,
                                                           gn, m.n_ff, m.n_embd, scales[0], scales[1], st);
                    launch_nvfp4_batch_sm61(d_w_down, d_exp_mid_pack_, d_exp_y_pack_,
                                            gn, m.n_embd, m.n_ff, scales[2], st);
                } else {
                    for (int gi = 0; gi < gn; ++gi) {
                        const float* xgi = d_exp_x_pack_ + static_cast<size_t>(gi) * m.n_embd;
                        float* mgi = d_exp_mid_pack_ + static_cast<size_t>(gi) * m.n_ff;
                        float* ygi = d_exp_y_pack_ + static_cast<size_t>(gi) * m.n_embd;
                        launch_gemv_sm61(static_cast<uint32_t>(el.gu_type), d_w_gate, xgi, mgi, m.n_ff, m.n_embd, st, scales[0]);
                        launch_gemv_sm61(static_cast<uint32_t>(el.gu_type), d_w_up,   xgi, d_sh_up_, m.n_ff, m.n_embd, st, scales[1]);
                        launch_swiglu_sm61(mgi, d_sh_up_, mgi, m.n_ff, st);
                        launch_gemv_sm61(static_cast<uint32_t>(el.d_type),  d_w_down, mgi, ygi, m.n_embd, m.n_ff, st, scales[2]);
                    }
                }
                for (int gi = 0; gi < gn; ++gi) {
                    const int t = grp[gi].first, k = grp[gi].second;
                    cudaMemcpyAsync(d_exp_parts_b_ + (static_cast<size_t>(t) * m.n_expert_used + k) * m.n_embd,
                                    d_exp_y_pack_ + static_cast<size_t>(gi) * m.n_embd,
                                    static_cast<size_t>(m.n_embd) * sizeof(float), cudaMemcpyDeviceToDevice, st);
                }
            }
        };

        // Pass 1: Launch all HIT unique experts immediately (moves them to MRU so Pass 2 won't evict them)
        std::vector<int> miss_eids;
        miss_eids.reserve(active_eids.size());
        for (int eid : active_eids) {
            const uint64_t key = (static_cast<uint64_t>(l) << 32) | static_cast<uint32_t>(eid);
            auto it = expert_map_.find(key);
            if (it != expert_map_.end()) {
                expert_hits_ += by_expert[eid].size();
                lru_list_.splice(lru_list_.begin(), lru_list_, it->second.second);
                const ExpertSlot& sl = expert_slots_[static_cast<size_t>(it->second.first)];
                run_expert_group(sl.d_ptr, sl.nvfp4_scales, by_expert[eid]);
            } else {
                miss_eids.push_back(eid);
            }
        }

        // Pass 2 & 3: Stream MISS unique experts in chunks of kExpertStageSlots on `copy_stream_`
        for (size_t base = 0; base < miss_eids.size(); base += kExpertStageSlots) {
            const size_t cnt = std::min<size_t>(kExpertStageSlots, miss_eids.size() - base);
            struct BatchMiss { int eid; uint8_t* d_blob; float scales[3]; };
            BatchMiss bm[kExpertStageSlots];
            for (size_t i = 0; i < cnt; ++i) {
                const int eid = miss_eids[base + i];
                const uint64_t key = (static_cast<uint64_t>(l) << 32) | static_cast<uint32_t>(eid);
                expert_misses_ += 1;
                if (by_expert[eid].size() > 1) expert_hits_ += (by_expert[eid].size() - 1);
                int slot_id = lru_list_.back();
                lru_list_.pop_back();
                ExpertSlot& sl = expert_slots_[static_cast<size_t>(slot_id)];
                if (sl.layer >= 0) {
                    uint64_t old_key = (static_cast<uint64_t>(sl.layer) << 32) | static_cast<uint32_t>(sl.expert_id);
                    expert_map_.erase(old_key);
                }
                uint8_t* stage_ptr = h_expert_stage_ + i * expert_slot_bytes_;
                const uint64_t f_off = reader_.expert_file_offset(l, eid);
                if (!reader_.pread_exact(f_off, stage_ptr, f_bytes, err)) return false;

                sl.nvfp4_scales[0] = sl.nvfp4_scales[1] = sl.nvfp4_scales[2] = 1.0f;
                if (el.gu_type == GGML_NVFP4 || el.d_type == GGML_NVFP4) {
                    const uint64_t tail_off = down_off + static_cast<uint64_t>(m.n_embd) * row_bytes_for_type(el.d_type, m.n_ff);
                    if (f_bytes >= tail_off + 12) std::memcpy(sl.nvfp4_scales, stage_ptr + tail_off, 12);
                }
                cudaError_t ce = cudaMemcpyAsync(sl.d_ptr, stage_ptr, f_bytes, cudaMemcpyHostToDevice, cst);
                if (ce != cudaSuccess) {
                    err = std::string("batch expert H2D DMA failed: ") + cudaGetErrorString(ce);
                    return false;
                }
                cudaEventRecord(static_cast<cudaEvent_t>(copy_events_[i]), cst);
                sl.layer = l;
                sl.expert_id = eid;
                lru_list_.push_front(slot_id);
                expert_map_[key] = {slot_id, lru_list_.begin()};
                bm[i].eid = eid;
                bm[i].d_blob = sl.d_ptr;
                bm[i].scales[0] = sl.nvfp4_scales[0];
                bm[i].scales[1] = sl.nvfp4_scales[1];
                bm[i].scales[2] = sl.nvfp4_scales[2];
            }
            for (size_t i = 0; i < cnt; ++i) {
                cudaStreamWaitEvent(st, static_cast<cudaEvent_t>(copy_events_[i]), 0);
                run_expert_group(bm[i].d_blob, bm[i].scales, by_expert[bm[i].eid]);
            }
            if (base + cnt < miss_eids.size()) {
                cudaStreamSynchronize(cst);
            }
        }

        for (int t = 0; t < T; ++t) {
            launch_moe_combine_sm61(d_exp_parts_b_ + static_cast<size_t>(t) * m.n_expert_used * m.n_embd,
                                    d_exp_wts_b_   + static_cast<size_t>(t) * 16,
                                    d_sh_out_b_    + static_cast<size_t>(t) * m.n_embd,
                                    d_block_out_b_ + static_cast<size_t>(t) * m.n_embd,
                                    m.n_embd, m.n_expert_used, st);
            launch_gr_post_sm61(d_R_b_ + static_cast<size_t>(t) * hc_dim,
                                d_block_out_b_ + static_cast<size_t>(t) * m.n_embd,
                                d_inject_b_ + static_cast<size_t>(t) * m.hc,
                                d_R_b_ + static_cast<size_t>(t) * hc_dim, m.n_embd, m.hc, st);
        }
    }

    // 3. LM Head: either all T rows (batched T=K+1 speculative verify) or just the last token
    if (compute_all_logits && T <= kMaxMtpK + 1 && d_logits_spec_) {
        run_gr_read_batch(output_hc_norm_, output_hc_down_, output_hc_up_, nullptr);
        launch_dev_gemm(output_w_, d_mixed_b_, d_logits_spec_, T, m.n_vocab, m.n_embd);
    } else if (compute_last_logits) {
        const float* d_R_last = d_R_b_ + static_cast<size_t>(T - 1) * hc_dim;
        launch_weighted_rmsnorm_sm61(d_R_last, static_cast<const float*>(output_hc_norm_.ptr),
                                     d_xn_, m.n_embd, m.hc, m.rms_eps, true, st);
        launch_dev_gemm(output_hc_down_, d_xn_, d_lo_, 1, m.hc_lr, hc_dim);
        launch_gr_down_silu_sm61(d_lo_, m.hc_lr, m.hc, st);
        launch_dev_gemm(output_hc_up_, d_lo_, d_gated_, 1, hc_dim, m.hc_lr);
        launch_gr_pre_gated_sm61(d_xn_, d_gated_, d_mixed_, m.n_embd, m.hc, st);
        launch_dev_gemm(output_w_, d_mixed_, d_logits_, 1, m.n_vocab, m.n_embd);
    }

    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("CUDA kernel error in forward_batch: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

void PascalQwen4Engine::rollback_to_spec_ckpt(int ckpt_idx) {
    if (ckpt_idx < 0 || ckpt_idx >= kMaxMtpK) return;
    const Qwen4Meta& m = reader_.meta();
    const int hc_dim   = m.hc * m.n_embd;
    cudaStream_t st    = static_cast<cudaStream_t>(stream_);
    for (int l = 0; l < m.n_layers; ++l) {
        if (!layers_[static_cast<size_t>(l)].is_qsa &&
            l < static_cast<int>(d_gdn_state_ckpt_[ckpt_idx].size()) &&
            d_gdn_state_ckpt_[ckpt_idx][static_cast<size_t>(l)]) {
            const size_t state_bytes = static_cast<size_t>(m.ssm_state_size) * m.ssm_v_heads * m.ssm_state_size * sizeof(float);
            const size_t conv_bytes  = static_cast<size_t>(m.ssm_conv_ch) * (m.ssm_d_conv - 1) * sizeof(float);
            cudaMemcpyAsync(d_gdn_state_[static_cast<size_t>(l)], d_gdn_state_ckpt_[ckpt_idx][static_cast<size_t>(l)],
                            state_bytes, cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(d_gdn_conv_state_[static_cast<size_t>(l)], d_gdn_conv_ckpt_[ckpt_idx][static_cast<size_t>(l)],
                            conv_bytes, cudaMemcpyDeviceToDevice, st);
        }
    }
    if (m.has_ple && d_ple_hist_ckpt_[ckpt_idx]) {
        cudaMemcpyAsync(d_ple_hist_, d_ple_hist_ckpt_[ckpt_idx],
                        static_cast<size_t>(hc_dim) * 9 * sizeof(float),
                        cudaMemcpyDeviceToDevice, st);
        ple_prev_[0] = ple_prev_ckpt_[ckpt_idx][0];
        ple_prev_[1] = ple_prev_ckpt_[ckpt_idx][1];
    }
}

int32_t PascalQwen4Engine::mtp_step(const float* d_R_in, int32_t next_tok, int pos, bool full_draft) {
    if (!mtp_ready_ || pos < 0 || pos >= mtp_max_ctx_) return -1;
    const Qwen4Meta& m = reader_.meta();
    const int hc_dim   = m.hc * m.n_embd;
    cudaStream_t st    = static_cast<cudaStream_t>(stream_);

    auto launch_dev_gemv = [&](const DevTensor& w, const float* x, float* y, int M, int K) {
        if (w.type_id == BASALT_ROW_I8) {
            launch_gemv_row_i8_sm61(static_cast<const int8_t*>(w.ptr), w.scales_ptr, x, y, M, K, st);
        } else if (w.type_id == BASALT_ROW_FP8) {
            launch_gemv_row_fp8_sm61(static_cast<const uint8_t*>(w.ptr),
                                     reinterpret_cast<const uint16_t*>(w.scales_ptr), x, y, M, K, st);
        } else {
            launch_gemv_sm61(w.type_id, w.ptr, x, y, M, K, st, 1.0f);
        }
    };

    auto run_mtp_gr_read = [&](const DevTensor& w_norm, const DevTensor& w_down,
                               const DevTensor& w_up, const DevTensor* w_inject) {
        launch_weighted_rmsnorm_sm61(d_mtp_R_, static_cast<const float*>(w_norm.ptr), d_xn_,
                                     m.n_embd, m.hc, m.rms_eps, true, st);
        launch_dev_gemv(w_down, d_xn_, d_lo_, m.hc_lr, hc_dim);
        launch_gr_down_silu_sm61(d_lo_, m.hc_lr, m.hc, st);
        launch_dev_gemv(w_up, d_lo_, d_gated_, hc_dim, m.hc_lr);
        launch_gr_pre_gated_sm61(d_xn_, d_gated_, d_mixed_, m.n_embd, m.hc, st);
        if (w_inject) {
            launch_dev_gemv(*w_inject, d_xn_, d_inject_, m.hc, hc_dim);
        }
    };

    // 1. Pre-FC norm + projection on hidden (whole-row RMSNorm across HC*N) and next_tok embedding
    launch_weighted_rmsnorm_sm61(d_R_in, static_cast<const float*>(mtp_.pre_fc_norm_hidden.ptr),
                                 d_mtp_hn_, hc_dim, 1, m.rms_eps, false, st);
    for (int c = 0; c < m.hc; ++c) {
        launch_dev_gemv(mtp_.fc_hidden, d_mtp_hn_ + static_cast<size_t>(c) * m.n_embd,
                        d_mtp_h2_ + static_cast<size_t>(c) * m.n_embd, m.n_embd, m.n_embd);
    }
    launch_embed_broadcast_sm61(tok_embd_.type_id, tok_embd_.ptr, next_tok, d_mtp_emb_, m.n_embd, 1, st);
    launch_weighted_rmsnorm_sm61(d_mtp_emb_, static_cast<const float*>(mtp_.pre_fc_norm_emb.ptr),
                                 d_mtp_en_, m.n_embd, 1, m.rms_eps, false, st);
    launch_dev_gemv(mtp_.fc_embedding, d_mtp_en_, d_mtp_e2_, m.n_embd, m.n_embd);
    launch_add_broadcast_hc_sm61(d_mtp_h2_, d_mtp_e2_, d_mtp_R_, m.hc, m.n_embd, st);

    // 2. Attention HC read + K/V projection + RoPE + append to MTP linear KV cache
    run_mtp_gr_read(mtp_.hc_attn_norm, mtp_.hc_attn_down, mtp_.hc_attn_up,
                    full_draft ? &mtp_.hc_attn_inject : nullptr);
    const int kv_dim = m.n_head_kv * m.head_dim;
    const int q_dim  = m.n_head * m.head_dim;
    launch_dev_gemv(mtp_.attn_k, d_mixed_, d_k_cur_, kv_dim, m.n_embd);
    launch_dev_gemv(mtp_.attn_v, d_mixed_, d_v_cur_, kv_dim, m.n_embd);
    launch_weighted_rmsnorm_sm61(d_k_cur_, static_cast<const float*>(mtp_.attn_k_norm.ptr), d_k_cur_,
                                 m.head_dim, m.n_head_kv, m.rms_eps, false, st);
    launch_rope_sm61(d_k_cur_, m.n_head_kv, m.head_dim, m.n_rot, pos, m.rope_base, st);
    launch_linear_kv_append_sm61(d_mtp_k_cache_, d_mtp_v_cache_, d_k_cur_, d_v_cur_,
                                 pos, m.n_head_kv, m.head_dim, st);

    if (!full_draft) return -1;

    // 3. Q projection + Attention over MTP KV[0..pos] + O projection + HC post
    launch_dev_gemv(mtp_.attn_q, d_mixed_, d_q_full_, 2 * q_dim, m.n_embd);
    launch_qsa_split_q_sm61(d_q_full_, d_q_cur_, m.n_head, m.head_dim, st);
    launch_weighted_rmsnorm_sm61(d_q_cur_, static_cast<const float*>(mtp_.attn_q_norm.ptr), d_q_cur_,
                                 m.head_dim, m.n_head, m.rms_eps, false, st);
    launch_rope_sm61(d_q_cur_, m.n_head, m.head_dim, m.n_rot, pos, m.rope_base, st);
    launch_linear_gqa_attn_sm61(d_q_cur_, d_mtp_k_cache_, d_mtp_v_cache_,
                                pos + 1, m.n_head, m.n_head_kv, m.head_dim, d_attn_out_, st);
    launch_qsa_gate_apply_sm61(d_attn_out_, d_q_full_, d_attn_gated_, m.n_head, m.head_dim, st);
    launch_dev_gemv(mtp_.attn_o, d_attn_gated_, d_block_out_, m.n_embd, q_dim);
    launch_gr_post_sm61(d_mtp_R_, d_block_out_, d_inject_, d_mtp_R_, m.n_embd, m.hc, st);

    // 4. MLP HC read + Router + 8 Resident Q2_0 Experts + Shared Expert + HC post
    run_mtp_gr_read(mtp_.hc_mlp_norm, mtp_.hc_mlp_down, mtp_.hc_mlp_up, &mtp_.hc_mlp_inject);
    launch_dev_gemv(mtp_.mlp_gate, d_mixed_, d_router_log_, m.n_expert, m.n_embd);
    launch_router_topk_sm61(d_router_log_, d_exp_ids_, d_exp_wts_,
                            m.n_expert, m.n_expert_used, m.norm_topk, st);
    cudaMemcpyAsync(h_exp_ids_, d_exp_ids_, static_cast<size_t>(m.n_expert_used) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, st);

    // Shared expert overlaps while h_exp_ids_ lands
    launch_dev_gemv(mtp_.mlp_sh_gate, d_mixed_, d_sh_gate_, m.n_ff, m.n_embd);
    launch_dev_gemv(mtp_.mlp_sh_up,   d_mixed_, d_sh_up_,   m.n_ff, m.n_embd);
    launch_swiglu_sm61(d_sh_gate_, d_sh_up_, d_sh_gate_, m.n_ff, st);
    launch_dev_gemv(mtp_.mlp_sh_down, d_sh_gate_, d_sh_out_, m.n_embd, m.n_ff);
    launch_shared_gate_scale_sm61(d_mixed_, static_cast<const float*>(mtp_.mlp_sh_gate_inp.ptr), d_sh_out_, m.n_embd, st);

    cudaStreamSynchronize(st);
    for (int k = 0; k < m.n_expert_used; ++k) {
        const int eid = h_exp_ids_[k];
        const uint8_t* blob = d_mtp_experts_ + static_cast<size_t>(eid) * static_cast<size_t>(mtp_expert_blob_bytes_);
        launch_q2_0_gate_up_swiglu_sm61(blob, d_mixed_, d_sh_up_, m.n_embd, m.n_ff, st);
        launch_q2_0_down_sm61(blob, d_sh_up_, d_exp_parts_ + static_cast<size_t>(k) * m.n_embd, m.n_embd, m.n_ff, st);
    }
    launch_moe_combine_sm61(d_exp_parts_, d_exp_wts_, d_sh_out_, d_block_out_, m.n_embd, m.n_expert_used, st);
    launch_gr_post_sm61(d_mtp_R_, d_block_out_, d_inject_, d_mtp_R_, m.n_embd, m.hc, st);

    // 5. Final HC mixer + Main LM Head (use 106k mtp/draft_vocab subset when available -> 2.34x faster!)
    run_mtp_gr_read(mtp_.hc_mixer_norm, mtp_.hc_mixer_down, mtp_.hc_mixer_up, nullptr);
    int32_t draft_tok = 0;
    if (d_mtp_draft_vocab_ && mtp_draft_vocab_size_ > 0 && output_w_.type_id == BASALT_ROW_I8) {
        launch_gemv_row_i8_indexed_sm61(static_cast<const int8_t*>(output_w_.ptr),
                                        output_w_.scales_ptr, d_mtp_draft_vocab_,
                                        d_mixed_, d_logits_, mtp_draft_vocab_size_, m.n_embd, st);
        launch_argmax_sm61(d_logits_, d_argmax_, mtp_draft_vocab_size_, st);
        int32_t sub_idx = 0;
        cudaMemcpyAsync(&sub_idx, d_argmax_, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        draft_tok = (sub_idx >= 0 && sub_idx < mtp_draft_vocab_size_)
                  ? h_mtp_draft_vocab_[static_cast<size_t>(sub_idx)]
                  : 0;
    } else {
        launch_dev_gemv(output_w_, d_mixed_, d_logits_, m.n_vocab, m.n_embd);
        launch_argmax_sm61(d_logits_, d_argmax_, m.n_vocab, st);
        cudaMemcpyAsync(&draft_tok, d_argmax_, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
    }
    return draft_tok;
}

int32_t PascalQwen4Engine::sample_next(const SamplingParams& sp) {
    return sample_from_logits(d_logits_, sp);
}

int32_t PascalQwen4Engine::sample_from_logits(const float* d_logits_row, const SamplingParams& sp) {
    const Qwen4Meta& m = reader_.meta();
    cudaStream_t st = static_cast<cudaStream_t>(stream_);

    if (sp.temperature <= 1e-5f) {
        launch_argmax_sm61(d_logits_row, d_argmax_, m.n_vocab, st);
        int32_t best = 0;
        cudaMemcpyAsync(&best, d_argmax_, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        return best;
    }

    // Top-K / Top-P temperature sampling on host
    std::vector<float> logits(static_cast<size_t>(m.n_vocab));
    cudaMemcpyAsync(logits.data(), d_logits_row, logits.size() * sizeof(float), cudaMemcpyDeviceToHost, st);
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

    // --- Batched Prefill (chunks of kMaxBatch = 32: batched dense GEMMs + grouped expert LRU!) ---
    const Qwen4Meta& m = reader_.meta();
    const int hc_dim   = m.hc * m.n_embd;
    cudaStream_t st    = static_cast<cudaStream_t>(stream_);

    auto t0 = std::chrono::steady_clock::now();
    stats.prompt_tokens = static_cast<int>(prompt_tokens.size());
    ensure_page_table_for(stats.prompt_tokens - 1);
    for (int i = 0; i < stats.prompt_tokens; i += kMaxBatch) {
        const int chunk = std::min(kMaxBatch, stats.prompt_tokens - i);
        const bool want_logits = (i + chunk >= stats.prompt_tokens);
        if (!forward_batch(prompt_tokens.data() + i, i, chunk, page_table, want_logits, err)) {
            kv_cache_->release_lease(lease, now_ns());
            return false;
        }
        // Populate MTP linear KV cache for prompt positions [0 .. prompt_tokens - 2]
        if (mtp_ready_) {
            if (i > 0 && (i - 1) < mtp_max_ctx_) {
                mtp_step(d_R_prev_chunk_, prompt_tokens[static_cast<size_t>(i)], i - 1, false);
            }
            const float* R_chunk_base = (chunk == 1) ? d_R_ : d_R_b_;
            for (int t = 0; t + 1 < chunk; ++t) {
                if (i + t < mtp_max_ctx_) {
                    mtp_step(R_chunk_base + static_cast<size_t>(t) * hc_dim,
                             prompt_tokens[static_cast<size_t>(i + t + 1)], i + t, false);
                }
            }
            const float* R_chunk_last = (chunk == 1) ? d_R_ : (d_R_b_ + static_cast<size_t>(chunk - 1) * hc_dim);
            cudaMemcpyAsync(want_logits ? d_R_last_ : d_R_prev_chunk_, R_chunk_last,
                            static_cast<size_t>(hc_dim) * sizeof(float),
                            cudaMemcpyDeviceToDevice, st);
        }
    }
    cudaStreamSynchronize(st);
    auto t1 = std::chrono::steady_clock::now();
    stats.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // --- Decode (with native MTP speculative decoding when available & greedy) ---
    auto td0 = std::chrono::steady_clock::now();
    int32_t next_tok = sample_next(sp);
    int cur_pos = stats.prompt_tokens;

    auto maybe_extend_kv_page = [&]() {
        if (all_tokens.size() % cfg_.kv_page_tokens == 0) {
            uint32_t added = kv_cache_->extend_lease(lease, all_tokens.data(), all_tokens.size(), now_ns());
            if (added > 0) {
                const uint32_t committed_phys = lease.phys_page_ids.back();
                if (cfg_.kv_q4) {
                    const size_t page_bytes = static_cast<size_t>(n_qsa_layers_) * cfg_.kv_page_tokens * m.n_head_kv * (m.head_dim / 32) * 18;
                    cudaMemcpyAsync(d_k_pool_q4_ + static_cast<size_t>(committed_phys) * page_bytes,
                                    d_k_pool_q4_ + static_cast<size_t>(tail_scratch_page) * page_bytes,
                                    page_bytes, cudaMemcpyDeviceToDevice, st);
                    cudaMemcpyAsync(d_v_pool_q4_ + static_cast<size_t>(committed_phys) * page_bytes,
                                    d_v_pool_q4_ + static_cast<size_t>(tail_scratch_page) * page_bytes,
                                    page_bytes, cudaMemcpyDeviceToDevice, st);
                } else {
                    const size_t page_elems = static_cast<size_t>(n_qsa_layers_) * cfg_.kv_page_tokens * m.n_head_kv * m.head_dim;
                    const size_t page_bytes = page_elems * sizeof(uint16_t);
                    cudaMemcpyAsync(d_k_pool_ + static_cast<size_t>(committed_phys) * page_elems,
                                    d_k_pool_ + static_cast<size_t>(tail_scratch_page) * page_elems,
                                    page_bytes, cudaMemcpyDeviceToDevice, st);
                    cudaMemcpyAsync(d_v_pool_ + static_cast<size_t>(committed_phys) * page_elems,
                                    d_v_pool_ + static_cast<size_t>(tail_scratch_page) * page_elems,
                                    page_bytes, cudaMemcpyDeviceToDevice, st);
                }
                page_table = lease.phys_page_ids;
                stats.kv_new_pages += added;
            }
        }
    };

    while (stats.generated_tokens < sp.max_tokens) {
        out_tokens.push_back(next_tok);
        all_tokens.push_back(next_tok);
        ++stats.generated_tokens;

        std::string piece = tokenizer_.decode_token(next_tok);
        if (on_token && !on_token(next_tok, piece)) break;
        if (tokenizer_.is_stop_token(next_tok)) break;
        if (stats.generated_tokens >= sp.max_tokens) break;

        maybe_extend_kv_page();

        const int max_k    = std::clamp(cfg_.mtp_draft_k, 1, kMaxMtpK);
        const int rem_page = static_cast<int>(cfg_.kv_page_tokens) - 1 - (cur_pos % static_cast<int>(cfg_.kv_page_tokens));
        const int rem_ctx  = mtp_max_ctx_ - 1 - cur_pos;
        const int rem_gen  = sp.max_tokens - stats.generated_tokens - 1;
        const int k_use    = (mtp_ready_ && sp.temperature <= 1e-5f && cur_pos > 0)
                           ? std::min({max_k, rem_page, rem_ctx, rem_gen})
                           : 0;

        if (k_use >= 1) {
            // 1. Chain k_use native 1-layer Q2_0 MTP draft steps (100% VRAM resident!)
            int32_t batch[kMaxMtpK + 1];
            batch[0] = next_tok;
            batch[1] = mtp_step(d_R_last_, next_tok, cur_pos - 1, true);
            for (int j = 1; j < k_use; ++j) {
                cudaMemcpyAsync(d_mtp_R_chain_, d_mtp_R_,
                                static_cast<size_t>(hc_dim) * sizeof(float),
                                cudaMemcpyDeviceToDevice, st);
                batch[j + 1] = mtp_step(d_mtp_R_chain_, batch[j], cur_pos - 1 + j, true);
            }

            // 2. Verify all T = k_use + 1 tokens in ONE batched forward pass
            const int T_ver = k_use + 1;
            ensure_page_table_for(cur_pos + k_use);
            if (!forward_batch_internal(batch, cur_pos, T_ver, page_table, false, true, true, err)) {
                kv_cache_->release_lease(lease, now_ns());
                return false;
            }

            // 3. Exact greedy verification prefix
            int a = 0;
            int32_t ver[kMaxMtpK + 1];
            for (int j = 0; j < k_use; ++j) {
                ver[j] = sample_from_logits(d_logits_spec_ + static_cast<size_t>(j) * m.n_vocab, sp);
                ++stats.mtp_drafted;
                if (ver[j] == batch[j + 1]) {
                    ++stats.mtp_accepted;
                    ++a;
                } else {
                    break;
                }
            }
            if (a == k_use) {
                ver[k_use] = sample_from_logits(d_logits_spec_ + static_cast<size_t>(k_use) * m.n_vocab, sp);
            } else {
                // Roll back GDN + PLE to post-row-a checkpoint (100% lossless!)
                rollback_to_spec_ckpt(a);
            }

            // 4. Emit accepted draft tokens ver[0..a-1] and keep MTP KV exact with main-model R
            bool stopped = false;
            for (int j = 0; j < a; ++j) {
                out_tokens.push_back(ver[j]);
                all_tokens.push_back(ver[j]);
                ++stats.generated_tokens;

                std::string piece_j = tokenizer_.decode_token(ver[j]);
                if (on_token && !on_token(ver[j], piece_j)) { stopped = true; break; }
                if (tokenizer_.is_stop_token(ver[j])) { stopped = true; break; }
                if (stats.generated_tokens >= sp.max_tokens) { stopped = true; break; }

                mtp_step(d_R_b_ + static_cast<size_t>(j) * hc_dim, ver[j], cur_pos + j, false);
            }
            if (stopped) break;

            cudaMemcpyAsync(d_R_last_, d_R_b_ + static_cast<size_t>(a) * hc_dim,
                            static_cast<size_t>(hc_dim) * sizeof(float),
                            cudaMemcpyDeviceToDevice, st);
            cur_pos += (a + 1);
            next_tok = ver[a];
        } else {
            if (mtp_ready_ && cur_pos > 0 && (cur_pos - 1) < mtp_max_ctx_) {
                mtp_step(d_R_last_, next_tok, cur_pos - 1, false);
            }
            ensure_page_table_for(cur_pos);
            if (!forward_token(next_tok, cur_pos, page_table, true, err)) {
                kv_cache_->release_lease(lease, now_ns());
                return false;
            }
            if (mtp_ready_) {
                cudaMemcpyAsync(d_R_last_, d_R_,
                                static_cast<size_t>(hc_dim) * sizeof(float),
                                cudaMemcpyDeviceToDevice, st);
            }
            next_tok = sample_next(sp);
            ++cur_pos;
        }
    }

    cudaStreamSynchronize(st);
    auto td1 = std::chrono::steady_clock::now();
    stats.decode_ms        = std::chrono::duration<double, std::milli>(td1 - td0).count();
    stats.expert_vram_hits = expert_hits_ - hits_before;
    stats.expert_vram_miss = expert_misses_ - miss_before;

    kv_cache_->release_lease(lease, now_ns());
    return true;
}

} // namespace basalt::scout::pascal
