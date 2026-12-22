// Copyright (c) 2026 FlopSter Studios (borrowllm.com). All rights reserved.
// MMAScout-Pascal (sm_61) — Standalone .basalt v2/v3 Reader (Host-only C++20, zero Blackwell deps).
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::scout::pascal {

// GGML / Basalt tensor type IDs
enum TensorType : uint32_t {
    GGML_F32    = 0,
    GGML_F16    = 1,
    GGML_Q4_0   = 2,
    GGML_Q5_0   = 6,
    GGML_Q5_1   = 7,
    GGML_Q8_0   = 8,
    GGML_Q3_K   = 11,
    GGML_Q4_K   = 12,
    GGML_Q5_K   = 13,
    GGML_Q6_K   = 14,
    GGML_IQ4_NL = 20,
    GGML_IQ4_XS = 23,
    GGML_BF16   = 30,
    GGML_NVFP4  = 40,
    BASALT_ROW_I8  = 100, // per-row int8 codes [out][in] + fp32 scales [out] (head_i8 / dense_i8)
    BASALT_ROW_FP8 = 101, // per-row E4M3FN codes [out][in] + bf16 scales [out] (hc_fp8)
};

struct BasaltSection {
    std::string name;
    uint64_t offset = 0;
    uint64_t bytes  = 0;
    uint8_t  part   = 0;
};

struct BasaltTensor {
    std::string name;
    uint32_t type_id = 0;
    std::string type_name;
    std::vector<uint64_t> shape;
    uint64_t file_offset        = 0; // absolute byte offset in .basalt file
    uint64_t bytes              = 0;
    uint64_t scales_file_offset = 0; // absolute byte offset of fp32[out] scales for BASALT_ROW_I8
    uint64_t scales_bytes       = 0;
};

struct ExpertLayerLayout {
    int layer          = 0;
    int gu_type        = 0;
    int d_type         = 0;
    uint64_t offset    = 0; // relative to experts section start
    uint64_t blob_bytes = 0;
};

struct Qwen4Meta {
    int n_layers       = 40;
    int n_embd         = 2048;
    int n_head         = 16;
    int n_head_kv      = 2;
    int head_dim       = 256;
    int qsa_interval   = 4;
    int n_rot          = 64;
    float rope_base    = 10000000.0f;
    float rms_eps      = 1e-6f;

    int hc             = 4;
    int hc_lr          = 256;

    int ssm_state_size = 128;
    int ssm_k_heads    = 16;
    int ssm_v_heads    = 32;
    int ssm_d_conv     = 4;
    int ssm_conv_ch    = 8192;
    int ssm_val_dim    = 4096;

    int n_expert       = 256;
    int n_expert_used  = 8;
    int n_ff           = 512;
    bool norm_topk     = true;

    int n_vocab        = 248320;
    int eos_token_id   = 248046;
    int pad_token_id   = 248044;

    // PLE (Per-Layer Embedding) n-gram config
    bool has_ple       = false;
    int ple_layer      = 1;
    int ple_dim        = 128;
    int32_t ple_eos    = 248044;
    uint64_t ple_mult[3]     = {};
    uint64_t ple_vocab[16]   = {};
    uint64_t ple_offset[16]  = {};
};

class BasaltReader {
public:
    BasaltReader() = default;
    ~BasaltReader();

    BasaltReader(const BasaltReader&) = delete;
    BasaltReader& operator=(const BasaltReader&) = delete;

    bool open(const std::string& path, std::string& err);
    void close();

    const std::string& path() const { return path_; }
    uint64_t file_bytes() const { return file_bytes_; }
    const Qwen4Meta& meta() const { return meta_; }

    const BasaltSection* find_section(const std::string& name) const;
    const BasaltTensor*  find_tensor(const std::string& name) const;
    const std::vector<ExpertLayerLayout>& expert_layers() const { return expert_layers_; }
    uint64_t experts_section_offset() const { return experts_sec_off_; }

    // Thread-safe positional read (handles >4 GiB offsets on Windows via ReadFile + OVERLAPPED)
    bool pread_exact(uint64_t abs_offset, void* dst, uint64_t n_bytes, std::string& err) const;
    bool read_section(const std::string& name, std::vector<uint8_t>& out, std::string& err) const;
    bool read_tensor(const std::string& name, std::vector<uint8_t>& out, std::string& err) const;

    // Compute expert blob absolute file offset
    uint64_t expert_file_offset(int layer, int expert_id) const;
    uint64_t expert_blob_bytes(int layer) const;

    // Native MTP drafter sections (mtp/dense, mtp/dense.index, mtp/experts)
    bool has_mtp() const { return has_mtp_; }
    const BasaltSection* mtp_experts_section() const { return find_section("mtp/experts"); }

private:
    bool parse_meta_json(const std::string& json_str, std::string& err);
    bool parse_dense_index(const std::string& text, std::string& err);
    bool parse_mtp_dense_index(const std::string& text, std::string& err);
    bool parse_experts_layout(const std::string& text, std::string& err);

    std::string path_;
    uint64_t file_bytes_ = 0;
    void* file_handle_   = nullptr; // Windows HANDLE or FILE*
    void* map_handle_    = nullptr; // Windows FileMapping HANDLE
    const uint8_t* mapped_base_ = nullptr; // MapViewOfFile / mmap base pointer
    bool has_mtp_        = false;

    std::vector<BasaltSection> sections_;
    std::unordered_map<std::string, size_t> section_map_;
    std::unordered_map<std::string, BasaltTensor> tensors_;
    std::vector<ExpertLayerLayout> expert_layers_;
    uint64_t experts_sec_off_ = 0;
    Qwen4Meta meta_{};
};

} // namespace basalt::scout::pascal
