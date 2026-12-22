// Copyright (c) 2026 FlopSter Studios (borrowllm.com). All rights reserved.
// MMAScout-Pascal (sm_61) — Standalone .basalt v2/v3 Reader Implementation.
#include "basalt/scout/pascal/basalt_reader.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifdef pascal
#undef pascal
#endif
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace basalt::scout::pascal {

namespace {

#pragma pack(push, 1)
struct RawHeader {
    char magic[8];
    uint32_t version;
    uint32_t n_sections;
    uint64_t file_bytes;
    uint8_t part;
    uint8_t extra_parts;
    uint8_t pad[6];
    uint8_t pack_id[32];
};

struct RawSectionEntry {
    char name[64];
    uint64_t offset;
    uint64_t bytes;
    uint8_t sha256[32];
    uint8_t part;
    uint8_t pad[15];
};
#pragma pack(pop)

static_assert(sizeof(RawHeader) == 64);
static_assert(sizeof(RawSectionEntry) == 128);

// Minimal, fast JSON DOM for parsing .basalt `meta` section (skips huge tokenizer arrays cleanly).
struct JsonVal {
    enum Kind { Null, Bool, Int, Float, String, Array, Object } kind = Null;
    bool b = false;
    int64_t i = 0;
    uint64_t u = 0;
    double f = 0.0;
    std::string s;
    std::vector<JsonVal> arr;
    std::unordered_map<std::string, JsonVal> obj;

    const JsonVal* get(const std::string& k) const {
        if (kind != Object) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
    int64_t as_i64(int64_t def = 0) const {
        if (kind == Int) return i;
        if (kind == Float) return static_cast<int64_t>(f);
        if (kind == Bool) return b ? 1 : 0;
        return def;
    }
    uint64_t as_u64(uint64_t def = 0) const {
        if (kind == Int) return u;
        if (kind == Float) return static_cast<uint64_t>(f);
        return def;
    }
    double as_f64(double def = 0.0) const {
        if (kind == Float) return f;
        if (kind == Int) return static_cast<double>(i);
        return def;
    }
};

struct JsonParser {
    const char* p;
    const char* end;

    void ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool skip_str() {
        if (p >= end || *p != '"') return false;
        ++p;
        while (p < end) {
            char c = *p++;
            if (c == '"') return true;
            if (c == '\\' && p < end) ++p;
        }
        return false;
    }

    bool skip_value() {
        ws();
        if (p >= end) return false;
        char c = *p;
        if (c == '"') return skip_str();
        if (c == '{') {
            ++p;
            ws();
            if (p < end && *p == '}') { ++p; return true; }
            while (p < end) {
                ws();
                if (!skip_str()) return false;
                ws();
                if (p >= end || *p != ':') return false;
                ++p;
                if (!skip_value()) return false;
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++p;
            ws();
            if (p < end && *p == ']') { ++p; return true; }
            while (p < end) {
                if (!skip_value()) return false;
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
            return false;
        }
        while (p < end && *p != ',' && *p != '}' && *p != ']' &&
               *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') ++p;
        return true;
    }

    bool parse_str(std::string& out) {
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
                    if (cp < 0x80) out.push_back((char)cp);
                    else if (cp < 0x800) {
                        out.push_back((char)(0xC0 | (cp >> 6)));
                        out.push_back((char)(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back((char)(0xE0 | (cp >> 12)));
                        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back((char)(0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default: out.push_back(e); break;
            }
        }
        return false;
    }

    bool parse_num(JsonVal& v) {
        const char* start = p;
        bool neg = false;
        if (p < end && *p == '-') { neg = true; ++p; }
        const char* digits = p;
        while (p < end && *p >= '0' && *p <= '9') ++p;
        if (p == digits) return false;
        bool is_flt = false;
        if (p < end && *p == '.') { is_flt = true; ++p; while (p < end && *p >= '0' && *p <= '9') ++p; }
        if (p < end && (*p == 'e' || *p == 'E')) {
            is_flt = true; ++p;
            if (p < end && (*p == '+' || *p == '-')) ++p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
        }
        std::string tok(start, (size_t)(p - start));
        if (!is_flt) {
            v.kind = JsonVal::Int;
            if (neg) {
                v.i = std::strtoll(tok.c_str(), nullptr, 10);
                v.u = static_cast<uint64_t>(v.i);
            } else {
                v.u = std::strtoull(tok.c_str(), nullptr, 10);
                v.i = static_cast<int64_t>(v.u);
            }
            v.f = static_cast<double>(v.i);
            return true;
        }
        v.kind = JsonVal::Float;
        v.f = std::strtod(tok.c_str(), nullptr);
        v.i = static_cast<int64_t>(v.f);
        v.u = static_cast<uint64_t>(v.f);
        return true;
    }

    bool parse_value(JsonVal& v, int max_arr = 64) {
        ws();
        if (p >= end) return false;
        char c = *p;
        if (c == '{') {
            ++p;
            v.kind = JsonVal::Object;
            ws();
            if (p < end && *p == '}') { ++p; return true; }
            while (p < end) {
                ws();
                std::string key;
                if (!parse_str(key)) return false;
                ws();
                if (p >= end || *p != ':') return false;
                ++p;
                // Skip giant tokenizer arrays inside gguf_kv (we load tokenizer from tokenizer/* sections)
                if (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges" ||
                    key == "tokenizer.ggml.token_type" || key == "tokenizer.chat_template") {
                    if (!skip_value()) return false;
                } else {
                    JsonVal child;
                    if (!parse_value(child, max_arr)) return false;
                    v.obj[std::move(key)] = std::move(child);
                }
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++p;
            v.kind = JsonVal::Array;
            ws();
            if (p < end && *p == ']') { ++p; return true; }
            while (p < end) {
                if ((int)v.arr.size() < max_arr) {
                    JsonVal child;
                    if (!parse_value(child, max_arr)) return false;
                    v.arr.push_back(std::move(child));
                } else {
                    if (!skip_value()) return false;
                }
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == '"') { v.kind = JsonVal::String; return parse_str(v.s); }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0)  { p += 4; v.kind = JsonVal::Bool; v.b = true; return true; }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) { p += 5; v.kind = JsonVal::Bool; v.b = false; return true; }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0)  { p += 4; v.kind = JsonVal::Null; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_num(v);
        return false;
    }
};

} // namespace

BasaltReader::~BasaltReader() {
    close();
}

void BasaltReader::close() {
#ifdef _WIN32
    if (mapped_base_) {
        UnmapViewOfFile(mapped_base_);
        mapped_base_ = nullptr;
    }
    if (map_handle_) {
        CloseHandle(static_cast<HANDLE>(map_handle_));
        map_handle_ = nullptr;
    }
#endif
    if (file_handle_) {
#ifdef _WIN32
        CloseHandle(static_cast<HANDLE>(file_handle_));
#else
        ::close(static_cast<int>(reinterpret_cast<intptr_t>(file_handle_)));
#endif
        file_handle_ = nullptr;
    }
    sections_.clear();
    section_map_.clear();
    tensors_.clear();
    expert_layers_.clear();
}

bool BasaltReader::open(const std::string& path, std::string& err) {
    close();
    path_ = path;

#ifdef _WIN32
    HANDLE h = CreateFileA(
        path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = "Failed to open .basalt file: " + path;
        return false;
    }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(h, &li)) {
        CloseHandle(h);
        err = "GetFileSizeEx failed: " + path;
        return false;
    }
    file_bytes_ = static_cast<uint64_t>(li.QuadPart);
    file_handle_ = static_cast<void*>(h);
    HANDLE hmap = CreateFileMappingA(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (hmap) {
        void* view = MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, 0);
        if (view) {
            map_handle_ = static_cast<void*>(hmap);
            mapped_base_ = static_cast<const uint8_t*>(view);
        } else {
            CloseHandle(hmap);
        }
    }
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "Failed to open .basalt file: " + path;
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        ::close(fd);
        err = "fstat failed: " + path;
        return false;
    }
    file_bytes_ = static_cast<uint64_t>(st.st_size);
    file_handle_ = reinterpret_cast<void*>(static_cast<intptr_t>(fd));
#endif

    RawHeader hdr{};
    if (!pread_exact(0, &hdr, sizeof(hdr), err)) return false;
    if (std::memcmp(hdr.magic, "BASALTMF", 8) != 0) {
        err = "Not a .basalt file (bad magic): " + path;
        return false;
    }
    if (hdr.version != 2 && hdr.version != 3) {
        err = "Unsupported .basalt version: " + std::to_string(hdr.version);
        return false;
    }
    if (hdr.extra_parts != 0) {
        err = "Multi-part .basalt packs are not yet supported in standalone Pascal runner";
        return false;
    }

    std::vector<RawSectionEntry> raw_secs(hdr.n_sections);
    if (!pread_exact(sizeof(RawHeader), raw_secs.data(),
                     static_cast<uint64_t>(hdr.n_sections) * sizeof(RawSectionEntry), err)) {
        return false;
    }

    sections_.reserve(hdr.n_sections);
    for (uint32_t i = 0; i < hdr.n_sections; ++i) {
        BasaltSection s;
        size_t nlen = 0;
        while (nlen < sizeof(raw_secs[i].name) && raw_secs[i].name[nlen] != '\0') ++nlen;
        s.name.assign(raw_secs[i].name, nlen);
        s.offset = raw_secs[i].offset;
        s.bytes  = raw_secs[i].bytes;
        s.part   = raw_secs[i].part;
        section_map_[s.name] = sections_.size();
        sections_.push_back(std::move(s));
    }

    if (const auto* exp_sec = find_section("experts")) {
        experts_sec_off_ = exp_sec->offset;
    }

    // Parse meta JSON
    std::vector<uint8_t> meta_raw;
    if (!read_section("meta", meta_raw, err)) return false;
    std::string meta_str(reinterpret_cast<const char*>(meta_raw.data()), meta_raw.size());
    if (!parse_meta_json(meta_str, err)) return false;

    // Parse dense.index if present (v3 dense pool: norms, SSM params, routers, PLE, HC inject)
    if (find_section("dense.index") && find_section("dense")) {
        std::vector<uint8_t> didx_raw;
        if (!read_section("dense.index", didx_raw, err)) return false;
        std::string didx_str(reinterpret_cast<const char*>(didx_raw.data()), didx_raw.size());
        if (!parse_dense_index(didx_str, err)) return false;
    }

    // Parse mtp/dense.index if present (native 1-layer Qwen4 MTP drafter)
    has_mtp_ = false;
    if (find_section("mtp/dense.index") && find_section("mtp/dense") && find_section("mtp/experts")) {
        std::vector<uint8_t> midx_raw;
        if (read_section("mtp/dense.index", midx_raw, err)) {
            std::string midx_str(reinterpret_cast<const char*>(midx_raw.data()), midx_raw.size());
            if (parse_mtp_dense_index(midx_str, err)) {
                has_mtp_ = true;
            }
        }
    }

    // Parse experts.layout if present
    if (find_section("experts.layout")) {
        std::vector<uint8_t> lay_raw;
        if (!read_section("experts.layout", lay_raw, err)) return false;
        std::string lay_str(reinterpret_cast<const char*>(lay_raw.data()), lay_raw.size());
        if (!parse_experts_layout(lay_str, err)) return false;
    }

    return true;
}

bool BasaltReader::pread_exact(uint64_t abs_offset, void* dst, uint64_t n_bytes, std::string& err) const {
    if (!file_handle_) {
        err = "BasaltReader not open";
        return false;
    }
    if (n_bytes == 0) return true;
    if (abs_offset > file_bytes_ || n_bytes > file_bytes_ - abs_offset) {
        err = "pread_exact out of bounds (off=" + std::to_string(abs_offset) +
              ", n=" + std::to_string(n_bytes) + ", file=" + std::to_string(file_bytes_) + ")";
        return false;
    }

    if (mapped_base_) {
        std::memcpy(dst, mapped_base_ + abs_offset, static_cast<size_t>(n_bytes));
        return true;
    }

    uint8_t* out = static_cast<uint8_t*>(dst);
    uint64_t done = 0;
#ifdef _WIN32
    HANDLE h = static_cast<HANDLE>(file_handle_);
    while (done < n_bytes) {
        uint64_t cur = abs_offset + done;
        DWORD chunk = static_cast<DWORD>(std::min<uint64_t>(n_bytes - done, 0x40000000ULL)); // 1 GiB max per ReadFile
        OVERLAPPED ov{};
        ov.Offset     = static_cast<DWORD>(cur & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(cur >> 32);
        DWORD got = 0;
        if (!ReadFile(h, out + done, chunk, &got, &ov) || got == 0) {
            err = "ReadFile failed at offset " + std::to_string(cur) + " (winerr=" + std::to_string(GetLastError()) + ")";
            return false;
        }
        done += got;
    }
#else
    int fd = static_cast<int>(reinterpret_cast<intptr_t>(file_handle_));
    while (done < n_bytes) {
        ssize_t got = ::pread(fd, out + done, static_cast<size_t>(n_bytes - done),
                              static_cast<off_t>(abs_offset + done));
        if (got <= 0) {
            err = "pread failed at offset " + std::to_string(abs_offset + done);
            return false;
        }
        done += static_cast<uint64_t>(got);
    }
#endif
    return true;
}

const BasaltSection* BasaltReader::find_section(const std::string& name) const {
    auto it = section_map_.find(name);
    return it == section_map_.end() ? nullptr : &sections_[it->second];
}

const BasaltTensor* BasaltReader::find_tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

bool BasaltReader::read_section(const std::string& name, std::vector<uint8_t>& out, std::string& err) const {
    const BasaltSection* s = find_section(name);
    if (!s) {
        err = "Missing .basalt section: " + name;
        return false;
    }
    out.resize(static_cast<size_t>(s->bytes));
    return pread_exact(s->offset, out.data(), s->bytes, err);
}

bool BasaltReader::read_tensor(const std::string& name, std::vector<uint8_t>& out, std::string& err) const {
    const BasaltTensor* t = find_tensor(name);
    if (!t) {
        err = "Missing .basalt tensor: " + name;
        return false;
    }
    out.resize(static_cast<size_t>(t->bytes));
    return pread_exact(t->file_offset, out.data(), t->bytes, err);
}

uint64_t BasaltReader::expert_file_offset(int layer, int expert_id) const {
    const auto& el = expert_layers_[static_cast<size_t>(layer)];
    return experts_sec_off_ + el.offset + static_cast<uint64_t>(expert_id) * el.blob_bytes;
}

uint64_t BasaltReader::expert_blob_bytes(int layer) const {
    return expert_layers_[static_cast<size_t>(layer)].blob_bytes;
}

bool BasaltReader::parse_meta_json(const std::string& json_str, std::string& err) {
    JsonParser ps{json_str.data(), json_str.data() + json_str.size()};
    JsonVal root;
    if (!ps.parse_value(root, 64) || root.kind != JsonVal::Object) {
        err = "Failed to parse .basalt meta JSON";
        return false;
    }

    const JsonVal* kv = root.get("gguf_kv");
    if (!kv || kv->kind != JsonVal::Object) {
        err = ".basalt meta missing gguf_kv";
        return false;
    }

    auto get_i = [&](const char* k, int def) -> int {
        const JsonVal* v = kv->get(k);
        return v ? static_cast<int>(v->as_i64(def)) : def;
    };
    auto get_f = [&](const char* k, float def) -> float {
        const JsonVal* v = kv->get(k);
        return v ? static_cast<float>(v->as_f64(def)) : def;
    };

    meta_.n_layers       = get_i("qwen4exp.block_count", 40);
    meta_.n_embd         = get_i("qwen4exp.embedding_length", 2048);
    meta_.n_head         = get_i("qwen4exp.attention.head_count", 16);
    meta_.n_head_kv      = get_i("qwen4exp.attention.head_count_kv", 2);
    meta_.head_dim       = get_i("qwen4exp.attention.key_length", 256);
    meta_.qsa_interval   = get_i("qwen4exp.full_attention_interval", 4);
    meta_.n_rot          = get_i("qwen4exp.rope.dimension_count", 64);
    meta_.rope_base      = get_f("qwen4exp.rope.freq_base", 10000000.0f);
    meta_.rms_eps        = get_f("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    meta_.hc             = get_i("qwen4exp.hyper_connection.count", 4);
    meta_.hc_lr          = get_i("qwen4exp.hyper_connection.low_rank", 256);
    meta_.ssm_state_size = get_i("qwen4exp.ssm.state_size", 128);
    meta_.ssm_k_heads    = get_i("qwen4exp.ssm.group_count", 16);
    meta_.ssm_v_heads    = get_i("qwen4exp.ssm.time_step_rank", 32);
    meta_.ssm_d_conv     = get_i("qwen4exp.ssm.conv_kernel", 4);
    meta_.ssm_conv_ch    = 2 * meta_.ssm_state_size * meta_.ssm_k_heads +
                           meta_.ssm_state_size * meta_.ssm_v_heads;
    meta_.ssm_val_dim    = meta_.ssm_state_size * meta_.ssm_v_heads;
    meta_.n_expert       = get_i("qwen4exp.expert_count", 256);
    meta_.n_expert_used  = get_i("qwen4exp.expert_used_count", 8);
    meta_.n_ff           = get_i("qwen4exp.expert_feed_forward_length", 512);
    meta_.norm_topk      = get_i("qwen4exp.expert_weights_norm", 1) != 0;
    meta_.eos_token_id   = get_i("tokenizer.ggml.eos_token_id", 248046);
    meta_.pad_token_id   = get_i("tokenizer.ggml.padding_token_id", 248044);

    if (const JsonVal* pl = kv->get("qwen4exp.ple.layers"); pl && !pl->arr.empty()) {
        meta_.has_ple   = true;
        meta_.ple_layer = static_cast<int>(pl->arr[0].as_i64(1));
        meta_.ple_dim   = get_i("qwen4exp.embedding_length_per_layer_input", 128);
        meta_.ple_eos   = static_cast<int32_t>(get_i("qwen4exp.ple.eos_token_id", 248044));
        if (const JsonVal* m = kv->get("qwen4exp.ple.layer_multipliers"); m && m->arr.size() >= 3) {
            for (int i = 0; i < 3; ++i) meta_.ple_mult[i] = m->arr[i].as_u64();
        }
        if (const JsonVal* vs = kv->get("qwen4exp.ple.head_vocab_sizes"); vs && vs->arr.size() >= 16) {
            for (int i = 0; i < 16; ++i) meta_.ple_vocab[i] = vs->arr[i].as_u64();
        }
        if (const JsonVal* ho = kv->get("qwen4exp.ple.head_offsets"); ho && ho->arr.size() >= 16) {
            for (int i = 0; i < 16; ++i) meta_.ple_offset[i] = ho->arr[i].as_u64();
        }
    }

    const BasaltSection* gg = find_section("gguf");
    const JsonVal* tensors = root.get("tensors");
    if (!gg || !tensors || tensors->kind != JsonVal::Object) {
        err = ".basalt meta missing tensors or gguf section";
        return false;
    }

    for (const auto& [name, tv] : tensors->obj) {
        BasaltTensor bt;
        bt.name = name;
        if (const JsonVal* tid = tv.get("type_id")) bt.type_id = static_cast<uint32_t>(tid->as_u64());
        if (const JsonVal* tn  = tv.get("type"))    bt.type_name = tn->s;
        if (const JsonVal* nb  = tv.get("bytes"))   bt.bytes = nb->as_u64();
        if (const JsonVal* sh  = tv.get("shape")) {
            for (const auto& d : sh->arr) bt.shape.push_back(d.as_u64());
        }
        const BasaltSection* sec = gg;
        if (const JsonVal* sn = tv.get("section"); sn && sn->kind == JsonVal::String) {
            sec = find_section(sn->s);
            if (!sec) {
                err = "Tensor " + name + " references missing section " + sn->s;
                return false;
            }
        }
        uint64_t rel_off = 0;
        if (const JsonVal* off = tv.get("offset")) rel_off = off->as_u64();
        bt.file_offset = sec->offset + rel_off;
        tensors_[name] = std::move(bt);
    }

    // 1. head_i8: replaces output.weight when absent from gguf
    if (const JsonVal* hi8 = root.get("head_i8"); hi8 && hi8->kind == JsonVal::Object) {
        if (tensors_.find("output.weight") == tensors_.end()) {
            std::string sec_name = "head_i8";
            if (const JsonVal* sn = hi8->get("section"); sn && sn->kind == JsonVal::String && !sn->s.empty()) {
                sec_name = sn->s;
            }
            const BasaltSection* sec = find_section(sec_name);
            if (!sec) {
                err = "head_i8 references missing section: " + sec_name;
                return false;
            }
            const uint64_t in_dim     = hi8->get("in")            ? hi8->get("in")->as_u64()            : 0;
            const uint64_t out_dim    = hi8->get("out")           ? hi8->get("out")->as_u64()           : 0;
            const uint64_t rel_off    = hi8->get("offset")        ? hi8->get("offset")->as_u64()        : 0;
            const uint64_t sc_rel_off = hi8->get("scales_offset") ? hi8->get("scales_offset")->as_u64() : (rel_off + out_dim * in_dim);
            if (in_dim == 0 || out_dim == 0) {
                err = "head_i8 missing valid in/out dimensions";
                return false;
            }
            BasaltTensor bt;
            bt.name               = "output.weight";
            bt.type_id            = BASALT_ROW_I8;
            bt.type_name          = "row_i8";
            bt.shape              = {in_dim, out_dim};
            bt.file_offset        = sec->offset + rel_off;
            bt.bytes              = out_dim * in_dim;
            bt.scales_file_offset = sec->offset + sc_rel_off;
            bt.scales_bytes       = out_dim * sizeof(float);
            tensors_["output.weight"] = std::move(bt);
        }
    }

    // 2. dense_i8 (only_copy: true): replaces dense projections absent from gguf
    if (const JsonVal* di8 = root.get("dense_i8"); di8 && di8->kind == JsonVal::Object) {
        std::string sec_name = "dense_i8";
        if (const JsonVal* sn = di8->get("section"); sn && sn->kind == JsonVal::String && !sn->s.empty()) {
            sec_name = sn->s;
        }
        const BasaltSection* sec = find_section(sec_name);
        const JsonVal* dtensors  = di8->get("tensors");
        if (sec && dtensors && dtensors->kind == JsonVal::Object) {
            for (const auto& [name, tv] : dtensors->obj) {
                if (tensors_.find(name) != tensors_.end()) continue;
                const uint64_t rel_off    = tv.get("offset")        ? tv.get("offset")->as_u64()        : 0;
                const uint64_t in_dim     = tv.get("in")            ? tv.get("in")->as_u64()            : 0;
                const uint64_t out_dim    = tv.get("out")           ? tv.get("out")->as_u64()           : 0;
                const uint64_t sc_rel_off = tv.get("scales_offset") ? tv.get("scales_offset")->as_u64() : (rel_off + out_dim * in_dim);
                if (in_dim == 0 || out_dim == 0) continue;
                BasaltTensor bt;
                bt.name               = name;
                bt.type_id            = BASALT_ROW_I8;
                bt.type_name          = "row_i8";
                bt.shape              = {in_dim, out_dim};
                bt.file_offset        = sec->offset + rel_off;
                bt.bytes              = out_dim * in_dim;
                bt.scales_file_offset = sec->offset + sc_rel_off;
                bt.scales_bytes       = out_dim * sizeof(float);
                tensors_[name] = std::move(bt);
            }
        }
    }

    // 3. hc_fp8: per-row E4M3FN [rows][cols] + BF16 [rows] scales for HC down/up matrices
    if (const JsonVal* hc8 = root.get("hc_fp8"); hc8 && hc8->kind == JsonVal::Object) {
        std::string sec_name = "hc_fp8";
        if (const JsonVal* sn = hc8->get("section"); sn && sn->kind == JsonVal::String && !sn->s.empty()) {
            sec_name = sn->s;
        }
        const BasaltSection* sec = find_section(sec_name);
        const JsonVal* htensors  = hc8->get("tensors");
        if (sec && htensors && htensors->kind == JsonVal::Object) {
            for (const auto& [name, tv] : htensors->obj) {
                if (tensors_.find(name) != tensors_.end()) continue;
                const uint64_t rows       = tv.get("rows")   ? tv.get("rows")->as_u64()   : 0;
                const uint64_t cols       = tv.get("cols")   ? tv.get("cols")->as_u64()   : 0;
                const uint64_t codes_off  = tv.get("codes")  ? tv.get("codes")->as_u64()  : 0;
                const uint64_t scales_off = tv.get("scales") ? tv.get("scales")->as_u64() : (codes_off + rows * cols);
                if (rows == 0 || cols == 0) continue;
                BasaltTensor bt;
                bt.name               = name;
                bt.type_id            = BASALT_ROW_FP8;
                bt.type_name          = "row_fp8";
                bt.shape              = {cols, rows};
                bt.file_offset        = sec->offset + codes_off;
                bt.bytes              = rows * cols;
                bt.scales_file_offset = sec->offset + scales_off;
                bt.scales_bytes       = rows * sizeof(uint16_t);
                tensors_[name] = std::move(bt);
            }
        }
    }

    if (const auto* emb = find_tensor("token_embd.weight"); emb && emb->shape.size() >= 2) {
        meta_.n_vocab = static_cast<int>(emb->shape[1]);
    }
    return true;
}

bool BasaltReader::parse_dense_index(const std::string& text, std::string& err) {
    const BasaltSection* dense_sec = find_section("dense");
    if (!dense_sec) {
        err = "dense.index present without dense section";
        return false;
    }
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        std::string name;
        int flags = 0, kind = 0;
        uint64_t file_off = 0, file_bytes = 0, pool_off = 0, dst_bytes = 0, ne0 = 0, ne1 = 0;
        if (!(ls >> name >> flags >> kind >> file_off >> file_bytes >> pool_off >> dst_bytes >> ne0 >> ne1)) {
            continue;
        }
        if (file_bytes == 0 || kind == 0) continue;
        if (tensors_.find(name) != tensors_.end()) continue;

        uint32_t tid = GGML_F32;
        std::string tname = "F32";
        if (kind == 4) {
            tid = GGML_BF16;
            tname = "BF16";
        } else if (kind == 5) {
            tid = GGML_F16;
            tname = "F16";
        } else if (kind == 2 || kind == 3 || kind == 1) {
            tid = GGML_F32;
            tname = "F32";
        } else {
            continue;
        }
        BasaltTensor bt;
        bt.name        = name;
        bt.type_id     = tid;
        bt.type_name   = tname;
        bt.shape       = {ne0, ne1 > 0 ? ne1 : 1};
        bt.file_offset = dense_sec->offset + file_off;
        bt.bytes       = file_bytes;
        tensors_[name] = std::move(bt);
    }
    return true;
}

bool BasaltReader::parse_mtp_dense_index(const std::string& text, std::string& err) {
    const BasaltSection* mtp_sec = find_section("mtp/dense");
    if (!mtp_sec) {
        err = "mtp/dense.index present without mtp/dense section";
        return false;
    }
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        std::string name, dtype;
        uint64_t rows = 0, cols = 0, off = 0, bytes = 0;
        if (!(ls >> name >> dtype >> rows >> cols >> off >> bytes)) continue;
        if (bytes == 0) continue;
        const std::string full_name = "mtp." + name;
        if (tensors_.find(full_name) != tensors_.end()) continue;

        uint32_t tid = GGML_F32;
        std::string tname = "F32";
        if (dtype == "q8_0") {
            tid = GGML_Q8_0;
            tname = "Q8_0";
        } else if (dtype == "bf16") {
            tid = GGML_BF16;
            tname = "BF16";
        } else if (dtype == "f16") {
            tid = GGML_F16;
            tname = "F16";
        } else if (dtype == "f32") {
            tid = GGML_F32;
            tname = "F32";
        } else {
            continue;
        }
        BasaltTensor bt;
        bt.name        = full_name;
        bt.type_id     = tid;
        bt.type_name   = tname;
        bt.shape       = {cols, rows};
        bt.file_offset = mtp_sec->offset + off;
        bt.bytes       = bytes;
        tensors_[full_name] = std::move(bt);
    }
    return true;
}

bool BasaltReader::parse_experts_layout(const std::string& text, std::string& err) {
    expert_layers_.clear();
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.empty() || line[0] == '#') continue;
        ExpertLayerLayout el{};
        std::istringstream ls(line);
        if (!(ls >> el.layer >> el.gu_type >> el.d_type >> el.offset >> el.blob_bytes)) {
            err = "Malformed experts.layout line: " + line;
            return false;
        }
        if (static_cast<size_t>(el.layer) >= expert_layers_.size()) {
            expert_layers_.resize(static_cast<size_t>(el.layer) + 1);
        }
        expert_layers_[static_cast<size_t>(el.layer)] = el;
    }
    if (static_cast<int>(expert_layers_.size()) != meta_.n_layers) {
        err = "experts.layout layer count mismatch: got " + std::to_string(expert_layers_.size()) +
              ", expected " + std::to_string(meta_.n_layers);
        return false;
    }
    return true;
}

} // namespace basalt::scout::pascal
