// Copyright (c) 2026 FlopSter Studios (borrowllm.com). All rights reserved.
// MMAScout-Pascal (sm_61) — Standalone GPT-2 / Qwen4 Byte-Level BPE Tokenizer Implementation.
#include "basalt/scout/pascal/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdlib>
#include <cstring>

namespace basalt::scout::pascal {

namespace {

void append_utf8(std::string& s, uint32_t cp) {
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

uint32_t next_utf8_cp(const std::string& s, size_t& i) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) { ++i; return c; }
    if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
        uint32_t cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
        i += 2; return cp;
    }
    if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
        uint32_t cp = ((c & 0x0F) << 12) |
                      ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                      (static_cast<unsigned char>(s[i + 2]) & 0x3F);
        i += 3; return cp;
    }
    if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
        uint32_t cp = ((c & 0x07) << 18) |
                      ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
                      ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
                      (static_cast<unsigned char>(s[i + 3]) & 0x3F);
        i += 4; return cp;
    }
    ++i;
    return c;
}

bool parse_json_str(const char*& p, const char* end, std::string& out) {
    if (p >= end || *p != '"') return false;
    ++p;
    out.clear();
    while (p < end) {
        char c = *p++;
        if (c == '"') return true;
        if (c != '\\') { out.push_back(c); continue; }
        if (p >= end) return false;
        char e = *p++;
        switch (e) {
            case '"':  out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/':  out.push_back('/'); break;
            case 'b':  out.push_back('\b'); break;
            case 'f':  out.push_back('\f'); break;
            case 'n':  out.push_back('\n'); break;
            case 'r':  out.push_back('\r'); break;
            case 't':  out.push_back('\t'); break;
            case 'u': {
                if (end - p < 4) return false;
                uint32_t cp = 0;
                for (int k = 0; k < 4; ++k) {
                    char h = *p++;
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= (uint32_t)(h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= (uint32_t)(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') cp |= (uint32_t)(h - 'A' + 10);
                    else return false;
                }
                if (cp >= 0xD800 && cp <= 0xDBFF && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                    p += 2;
                    uint32_t cp2 = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = *p++;
                        cp2 <<= 4;
                        if (h >= '0' && h <= '9') cp2 |= (uint32_t)(h - '0');
                        else if (h >= 'a' && h <= 'f') cp2 |= (uint32_t)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp2 |= (uint32_t)(h - 'A' + 10);
                        else return false;
                    }
                    if (cp2 >= 0xDC00 && cp2 <= 0xDFFF) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (cp2 - 0xDC00);
                    }
                }
                append_utf8(out, cp);
                break;
            }
            default: out.push_back(e); break;
        }
    }
    return false;
}

} // namespace

void Qwen4Tokenizer::init_byte_tables() {
    bool is_direct[256] = {};
    for (int b = '!'; b <= '~'; ++b) is_direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) is_direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) is_direct[b] = true;

    cp_to_byte_.clear();
    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : extra++;
        byte_to_u8_[b].clear();
        append_utf8(byte_to_u8_[b], cp);
        cp_to_byte_[cp] = static_cast<uint8_t>(b);
    }
}

std::string Qwen4Tokenizer::bytes_to_unicode(const std::string& raw) const {
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char c : raw) out += byte_to_u8_[c];
    return out;
}

std::string Qwen4Tokenizer::unicode_to_bytes(const std::string& u8) const {
    std::string out;
    out.reserve(u8.size());
    size_t i = 0;
    while (i < u8.size()) {
        uint32_t cp = next_utf8_cp(u8, i);
        auto it = cp_to_byte_.find(cp);
        if (it != cp_to_byte_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            append_utf8(out, cp);
        }
    }
    return out;
}

bool Qwen4Tokenizer::load(const BasaltReader& reader, std::string& err) {
    init_byte_tables();
    eos_id_       = reader.meta().eos_token_id;
    endoftext_id_ = reader.meta().pad_token_id;

    // 1. Load vocab.json
    std::vector<uint8_t> vocab_raw;
    if (!reader.read_section("tokenizer/vocab.json", vocab_raw, err)) return false;

    const char* p = reinterpret_cast<const char*>(vocab_raw.data());
    const char* end = p + vocab_raw.size();
    auto ws = [&]() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; };

    id_to_tok_.clear();
    tok_to_id_.clear();
    tok_to_id_.reserve(260000);
    ws();
    if (p >= end || *p != '{') { err = "vocab.json does not start with '{'"; return false; }
    ++p;
    while (p < end) {
        ws();
        if (p < end && *p == '}') break;
        std::string tok;
        if (!parse_json_str(p, end, tok)) { err = "vocab.json parse string failed"; return false; }
        ws();
        if (p >= end || *p != ':') { err = "vocab.json expected ':'"; return false; }
        ++p;
        ws();
        int32_t id = static_cast<int32_t>(std::strtol(p, const_cast<char**>(&p), 10));
        if (id >= 0) {
            if (static_cast<size_t>(id) >= id_to_tok_.size()) {
                id_to_tok_.resize(static_cast<size_t>(id) + 1);
            }
            id_to_tok_[static_cast<size_t>(id)] = tok;
            tok_to_id_[std::move(tok)] = id;
        }
        ws();
        if (p < end && *p == ',') ++p;
    }

    // 2. Load token_type.json (if present) to identify special/control tokens (type == 3 or 4)
    token_type_.assign(id_to_tok_.size(), 1);
    special_to_id_.clear();
    special_tokens_sorted_.clear();
    std::vector<uint8_t> tt_raw;
    if (reader.read_section("tokenizer/token_type.json", tt_raw, err)) {
        const char* q = reinterpret_cast<const char*>(tt_raw.data());
        const char* qend = q + tt_raw.size();
        size_t idx = 0;
        while (q < qend && idx < token_type_.size()) {
            while (q < qend && !(*q >= '0' && *q <= '9')) ++q;
            if (q >= qend) break;
            int val = static_cast<int>(std::strtol(q, const_cast<char**>(&q), 10));
            token_type_[idx] = static_cast<uint8_t>(val);
            if ((val == 3 || val == 4) && !id_to_tok_[idx].empty()) {
                special_to_id_[id_to_tok_[idx]] = static_cast<int32_t>(idx);
                special_tokens_sorted_.push_back(id_to_tok_[idx]);
            }
            ++idx;
        }
    }
    err.clear();

    // Also make sure key Qwen4 special tokens are registered
    for (const char* sp : {"<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"}) {
        auto it = tok_to_id_.find(sp);
        if (it != tok_to_id_.end() && special_to_id_.find(sp) == special_to_id_.end()) {
            special_to_id_[sp] = it->second;
            special_tokens_sorted_.push_back(sp);
        }
    }
    std::sort(special_tokens_sorted_.begin(), special_tokens_sorted_.end(),
              [](const std::string& a, const std::string& b) { return a.size() > b.size(); });

    if (auto it = tok_to_id_.find("<|im_start|>"); it != tok_to_id_.end()) im_start_id_ = it->second;
    if (auto it = tok_to_id_.find("<|im_end|>");   it != tok_to_id_.end()) im_end_id_   = it->second;
    if (auto it = tok_to_id_.find("<|endoftext|>"); it != tok_to_id_.end()) endoftext_id_ = it->second;

    // 3. Load merges.txt
    std::vector<uint8_t> merges_raw;
    if (!reader.read_section("tokenizer/merges.txt", merges_raw, err)) return false;
    merge_rank_.clear();
    merge_rank_.reserve(260000);
    const char* mp = reinterpret_cast<const char*>(merges_raw.data());
    const char* mend = mp + merges_raw.size();
    int32_t rank = 0;
    while (mp < mend) {
        const char* line_start = mp;
        while (mp < mend && *mp != '\n' && *mp != '\r') ++mp;
        size_t len = static_cast<size_t>(mp - line_start);
        while (mp < mend && (*mp == '\n' || *mp == '\r')) ++mp;
        if (len == 0) continue;
        if (len >= 8 && std::memcmp(line_start, "#version", 8) == 0) continue;
        merge_rank_.emplace(std::string(line_start, len), rank++);
    }

    return true;
}

void Qwen4Tokenizer::bpe_encode_chunk(const std::string& raw_chunk, std::vector<int32_t>& out) const {
    if (raw_chunk.empty()) return;
    std::string u8 = bytes_to_unicode(raw_chunk);

    // Split into individual UTF-8 codepoints (each is 1 byte in GPT-2 byte alphabet)
    std::vector<std::string> syms;
    syms.reserve(raw_chunk.size());
    size_t i = 0;
    while (i < u8.size()) {
        size_t start = i;
        next_utf8_cp(u8, i);
        syms.emplace_back(u8.data() + start, i - start);
    }

    // Standard greedy BPE merge loop
    while (syms.size() >= 2) {
        int32_t best_rank = INT_MAX;
        size_t best_idx = 0;
        for (size_t k = 0; k + 1 < syms.size(); ++k) {
            std::string pair;
            pair.reserve(syms[k].size() + 1 + syms[k + 1].size());
            pair += syms[k];
            pair.push_back(' ');
            pair += syms[k + 1];
            auto it = merge_rank_.find(pair);
            if (it != merge_rank_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = k;
            }
        }
        if (best_rank == INT_MAX) break;
        syms[best_idx] += syms[best_idx + 1];
        syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_idx + 1));
    }

    for (const auto& s : syms) {
        auto it = tok_to_id_.find(s);
        if (it != tok_to_id_.end()) {
            out.push_back(it->second);
        }
    }
}

std::vector<int32_t> Qwen4Tokenizer::encode(const std::string& text) const {
    std::vector<int32_t> out;
    size_t pos = 0;
    while (pos < text.size()) {
        // Check special tokens first (longest match)
        bool matched_special = false;
        if (text[pos] == '<') {
            for (const auto& sp : special_tokens_sorted_) {
                if (pos + sp.size() <= text.size() &&
                    std::memcmp(text.data() + pos, sp.data(), sp.size()) == 0) {
                    out.push_back(special_to_id_.at(sp));
                    pos += sp.size();
                    matched_special = true;
                    break;
                }
            }
        }
        if (matched_special) continue;

        // Pre-tokenize into Qwen4-style word/number/newline chunks
        size_t start = pos;
        unsigned char c = static_cast<unsigned char>(text[pos]);
        if (c == '\r' || c == '\n') {
            while (pos < text.size() && (text[pos] == '\r' || text[pos] == '\n')) ++pos;
        } else if (std::isdigit(c)) {
            ++pos; // Qwen4 splits single digits (\p{N})
        } else if (c == ' ' && pos + 1 < text.size() && std::isalpha(static_cast<unsigned char>(text[pos + 1]))) {
            ++pos;
            while (pos < text.size() && std::isalpha(static_cast<unsigned char>(text[pos]))) ++pos;
        } else if (std::isalpha(c) || c >= 0x80) {
            while (pos < text.size()) {
                unsigned char ch = static_cast<unsigned char>(text[pos]);
                if (std::isalpha(ch) || ch >= 0x80) ++pos;
                else break;
            }
        } else if (c == ' ' || c == '\t') {
            while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t')) ++pos;
            // If followed by non-space, leave the last space attached to the next word (GPT-2 convention)
            if (pos - start > 1 && pos < text.size() && text[pos] != '\n' && text[pos] != '\r') {
                --pos;
            }
        } else {
            // Punctuation / symbols
            ++pos;
            while (pos < text.size()) {
                unsigned char ch = static_cast<unsigned char>(text[pos]);
                if (ch == '<' || ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' ||
                    std::isalnum(ch) || ch >= 0x80) break;
                ++pos;
            }
        }
        bpe_encode_chunk(text.substr(start, pos - start), out);
    }
    return out;
}

std::string Qwen4Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_tok_.size()) return {};
    if (id < static_cast<int32_t>(token_type_.size()) &&
        (token_type_[static_cast<size_t>(id)] == 3 || token_type_[static_cast<size_t>(id)] == 4)) {
        return id_to_tok_[static_cast<size_t>(id)];
    }
    return unicode_to_bytes(id_to_tok_[static_cast<size_t>(id)]);
}

std::string Qwen4Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) out += decode_token(id);
    return out;
}

std::string Qwen4Tokenizer::format_chat(const std::string& system_prompt,
                                        const std::string& user_prompt,
                                        bool enable_thinking) const {
    std::string s;
    if (!system_prompt.empty()) {
        s += "<|im_start|>system\n" + system_prompt + "<|im_end|>\n";
    }
    s += "<|im_start|>user\n" + user_prompt + "<|im_end|>\n<|im_start|>assistant\n";
    if (!enable_thinking) {
        s += "<think>\n\n</think>\n\n";
    }
    return s;
}

} // namespace basalt::scout::pascal
