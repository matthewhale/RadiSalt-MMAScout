// Copyright (c) 2026 FlopSter Studios (borrowllm.com). All rights reserved.
// MMAScout-Pascal (sm_61) — Standalone GPT-2 / Qwen4 Byte-Level BPE Tokenizer.
#pragma once

#include "basalt/scout/pascal/basalt_reader.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::scout::pascal {

class Qwen4Tokenizer {
public:
    bool load(const BasaltReader& reader, std::string& err);

    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode_token(int32_t id) const;
    std::string decode(const std::vector<int32_t>& ids) const;

    // Format a simple Qwen4 ChatML prompt:
    // <|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n
    std::string format_chat(const std::string& system_prompt,
                            const std::string& user_prompt,
                            bool enable_thinking = false) const;

    int32_t eos_id() const { return eos_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    int32_t im_start_id() const { return im_start_id_; }
    bool is_stop_token(int32_t id) const {
        return id == eos_id_ || id == im_end_id_ || id == endoftext_id_;
    }

private:
    void init_byte_tables();
    std::string bytes_to_unicode(const std::string& raw) const;
    std::string unicode_to_bytes(const std::string& u8) const;
    void bpe_encode_chunk(const std::string& raw_chunk, std::vector<int32_t>& out) const;

    std::vector<std::string> id_to_tok_;
    std::vector<uint8_t> token_type_;
    std::unordered_map<std::string, int32_t> tok_to_id_;
    std::unordered_map<std::string, int32_t> special_to_id_;
    std::vector<std::string> special_tokens_sorted_; // longest first
    std::unordered_map<std::string, int32_t> merge_rank_; // "a b" -> rank

    std::string byte_to_u8_[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;

    int32_t eos_id_       = 248046;
    int32_t im_end_id_    = 248046;
    int32_t im_start_id_  = 248045;
    int32_t endoftext_id_ = 248044;
};

} // namespace basalt::scout::pascal
