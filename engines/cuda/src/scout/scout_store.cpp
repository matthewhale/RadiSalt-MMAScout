// src/scout/scout_store.cpp - DirectFile unbuffered NVMe + CUDA pinned host RAM MoE expert store.
#include "basalt/scout/scout_store.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace basalt::scout {

namespace {

constexpr uint64_t kAlign = basalt::platform::DirectFile::alignment();

uint64_t align_down(uint64_t v) { return v & ~(kAlign - 1); }
uint64_t align_up(uint64_t v) { return (v + kAlign - 1) & ~(kAlign - 1); }

bool read_file_text(const std::string& path, std::string& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "ScoutExpertStore: cannot open " + path;
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

/// Minimal targeted parser for `"key": "value"` inside `"weight_map": { ... }`.
bool parse_weight_map(const std::string& text, std::unordered_map<std::string, std::string>& out) {
    size_t pos = text.find("\"weight_map\"");
    if (pos == std::string::npos) return false;
    pos = text.find('{', pos);
    if (pos == std::string::npos) return false;
    size_t end = text.find('}', pos);
    if (end == std::string::npos) return false;
    ++pos;
    while (pos < end) {
        size_t k1 = text.find('"', pos);
        if (k1 == std::string::npos || k1 >= end) break;
        size_t k2 = text.find('"', k1 + 1);
        if (k2 == std::string::npos || k2 >= end) break;
        size_t v1 = text.find('"', k2 + 1);
        if (v1 == std::string::npos || v1 >= end) break;
        size_t v2 = text.find('"', v1 + 1);
        if (v2 == std::string::npos || v2 >= end) break;
        out.emplace(text.substr(k1 + 1, k2 - k1 - 1), text.substr(v1 + 1, v2 - v1 - 1));
        pos = v2 + 1;
    }
    return !out.empty();
}

/// Parse safetensors header JSON for tensor name -> (data_start, data_end).
bool parse_safetensors_header(const std::string& path,
                              uint64_t& data_base,
                              std::unordered_map<std::string, std::pair<uint64_t, uint64_t>>& offsets,
                              std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "ScoutExpertStore: cannot open shard " + path;
        return false;
    }
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (128ull << 20)) {
        err = "ScoutExpertStore: bad safetensors header in " + path;
        return false;
    }
    std::string hdr(hdr_len, '\0');
    f.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
    if (!f) {
        err = "ScoutExpertStore: truncated safetensors header in " + path;
        return false;
    }
    data_base = 8 + hdr_len;

    // Scan each `"tensor_name": { ... "data_offsets": [s, e] ... }`
    size_t pos = 0;
    while (true) {
        size_t do_pos = hdr.find("\"data_offsets\"", pos);
        if (do_pos == std::string::npos) break;
        // Walk backwards to find the enclosing `{` and preceding `"tensor_name"`
        size_t obj_open = hdr.rfind('{', do_pos);
        if (obj_open == std::string::npos) break;
        size_t name_q2 = hdr.rfind('"', obj_open);
        if (name_q2 == std::string::npos || name_q2 == 0) break;
        size_t name_q1 = hdr.rfind('"', name_q2 - 1);
        if (name_q1 == std::string::npos) break;
        std::string name = hdr.substr(name_q1 + 1, name_q2 - name_q1 - 1);

        size_t lb = hdr.find('[', do_pos);
        size_t comma = hdr.find(',', lb);
        size_t rb = hdr.find(']', comma);
        if (lb == std::string::npos || comma == std::string::npos || rb == std::string::npos) break;
        uint64_t s = std::stoull(hdr.substr(lb + 1, comma - lb - 1));
        uint64_t e = std::stoull(hdr.substr(comma + 1, rb - comma - 1));
        offsets.emplace(std::move(name), std::make_pair(s, e));
        pos = rb + 1;
    }
    return !offsets.empty();
}

TensorSlice make_slice(int shard_idx, uint64_t abs_off, uint64_t nbytes) {
    TensorSlice ts;
    ts.shard_idx = shard_idx;
    ts.data_offset = abs_off;
    ts.nbytes = nbytes;
    ts.aligned_off = align_down(abs_off);
    ts.lead_pad = static_cast<uint32_t>(abs_off - ts.aligned_off);
    ts.aligned_len = static_cast<uint32_t>(align_up(ts.lead_pad + nbytes));
    return ts;
}

}  // namespace

ScoutExpertStore::~ScoutExpertStore() { close(); }

void ScoutExpertStore::close() {
    for (auto& s : shards_) {
        if (s.df) s.df->close();
    }
    shards_.clear();
    records_.clear();
    pinned_map_.clear();
    if (pinned_pool_) {
        cudaFreeHost(pinned_pool_);
        pinned_pool_ = nullptr;
        pinned_pool_bytes_ = 0;
    }
    if (io_scratch_) {
        basalt::platform::DirectFile::free_aligned(io_scratch_);
        io_scratch_ = nullptr;
        io_scratch_bytes_ = 0;
    }
    if (stage_pinned_) {
        cudaFreeHost(stage_pinned_);
        stage_pinned_ = nullptr;
        stage_pinned_bytes_ = 0;
    }
}

bool ScoutExpertStore::bypasses_cache() const {
    return !shards_.empty() && shards_[0].df && shards_[0].df->bypasses_cache();
}

bool ScoutExpertStore::open_hf_moe_dir(const std::string& model_dir, int num_layers, int num_experts,
                                       int io_workers, std::string& err) {
    close();
    num_layers_ = num_layers;
    num_experts_ = num_experts;

    std::string idx_text;
    if (!read_file_text(model_dir + "/model.safetensors.index.json", idx_text, err)) return false;

    std::unordered_map<std::string, std::string> weight_map;
    if (!parse_weight_map(idx_text, weight_map)) {
        err = "ScoutExpertStore: failed to parse weight_map";
        return false;
    }

    // Open unique shards via DirectFile (unbuffered IOCP / io_uring)
    std::unordered_map<std::string, int> shard_id_map;
    struct ShardMeta {
        uint64_t data_base = 0;
        std::unordered_map<std::string, std::pair<uint64_t, uint64_t>> offsets;
    };
    std::vector<ShardMeta> metas;

    for (const auto& kv : weight_map) {
        if (kv.first.find(".mlp.experts.") == std::string::npos) continue;
        if (shard_id_map.count(kv.second)) continue;
        int sid = static_cast<int>(shards_.size());
        shard_id_map[kv.second] = sid;
        Shard sh;
        sh.path = model_dir + "/" + kv.second;
        sh.df = std::make_unique<basalt::platform::DirectFile>();
        if (!sh.df->open(sh.path, err, io_workers, /*mapped_elsewhere=*/false)) return false;
        ShardMeta meta;
        if (!parse_safetensors_header(sh.path, meta.data_base, meta.offsets, err)) return false;
        shards_.push_back(std::move(sh));
        metas.push_back(std::move(meta));
    }

    records_.resize(static_cast<size_t>(num_layers) * num_experts);
    total_expert_bytes_ = 0;
    size_t max_slice_aligned = 0;

    auto resolve_sub = [&](const std::string& key, uint64_t sub_idx, uint64_t sub_count, TensorSlice& out) -> bool {
        auto wit = weight_map.find(key);
        if (wit == weight_map.end()) {
            err = "ScoutExpertStore: missing tensor " + key;
            return false;
        }
        int sid = shard_id_map[wit->second];
        auto oit = metas[sid].offsets.find(key);
        if (oit == metas[sid].offsets.end()) {
            err = "ScoutExpertStore: missing header offset for " + key;
            return false;
        }
        uint64_t s = oit->second.first;
        uint64_t e = oit->second.second;
        uint64_t total_len = e - s;
        uint64_t slice_len = total_len / sub_count;
        uint64_t slice_off = s + sub_idx * slice_len;
        out = make_slice(sid, metas[sid].data_base + slice_off, slice_len);
        max_slice_aligned = std::max<size_t>(max_slice_aligned, out.aligned_len);
        return true;
    };

    // Detect packed 3D expert layout (e.g. Qwen4-35B-A3B) vs per-expert layout (e.g. OLMoE)
    std::string packed_prefix;
    if (weight_map.count("model.language_model.layers.0.mlp.experts.gate_up_proj")) {
        packed_prefix = "model.language_model.layers.";
    } else if (weight_map.count("model.layers.0.mlp.experts.gate_up_proj")) {
        packed_prefix = "model.layers.";
    }

    for (int l = 0; l < num_layers; ++l) {
        for (int e = 0; e < num_experts; ++e) {
            ExpertRecord& rec = records_[static_cast<size_t>(l) * num_experts + e];
            rec.layer = l;
            rec.expert = e;
            if (!packed_prefix.empty()) {
                const std::string pfx = packed_prefix + std::to_string(l) + ".mlp.experts.";
                if (!resolve_sub(pfx + "gate_up_proj", static_cast<uint64_t>(e), static_cast<uint64_t>(num_experts), rec.gate)) return false;
                rec.up = TensorSlice{};  // fused into gate_up_proj -> only 2 DirectFile reads per expert!
                if (!resolve_sub(pfx + "down_proj", static_cast<uint64_t>(e), static_cast<uint64_t>(num_experts), rec.down)) return false;
            } else {
                const std::string pfx = "model.layers." + std::to_string(l) + ".mlp.experts." + std::to_string(e) + ".";
                if (!resolve_sub(pfx + "gate_proj.weight", 0, 1, rec.gate)) return false;
                if (!resolve_sub(pfx + "up_proj.weight", 0, 1, rec.up)) return false;
                if (!resolve_sub(pfx + "down_proj.weight", 0, 1, rec.down)) return false;
            }
            total_expert_bytes_ += rec.total_bytes();
            expert_bytes_ = rec.total_bytes();
        }
    }

    // Allocate DirectFile aligned scratch buffer + pinned staging buffer (cap batch to 128 experts/layer)
    const size_t max_batch = std::min<size_t>(static_cast<size_t>(num_experts), 128);
    const size_t slices_per_exp = packed_prefix.empty() ? 3 : 2;
    io_scratch_bytes_ = max_batch * slices_per_exp * align_up(max_slice_aligned);
    io_scratch_ = static_cast<uint8_t*>(basalt::platform::DirectFile::alloc_aligned(io_scratch_bytes_));
    if (!io_scratch_) {
        err = "ScoutExpertStore: failed to alloc DirectFile scratch";
        return false;
    }

    stage_pinned_bytes_ = max_batch * expert_bytes_;
    if (cudaHostAlloc(&stage_pinned_, stage_pinned_bytes_, cudaHostAllocDefault) != cudaSuccess) {
        err = "ScoutExpertStore: cudaHostAlloc failed for stage_pinned_";
        return false;
    }
    return true;
}

bool ScoutExpertStore::build_pinned_ram_cache(int pin_k, std::string& err) {
    pinned_map_.clear();
    if (pinned_pool_) {
        cudaFreeHost(pinned_pool_);
        pinned_pool_ = nullptr;
        pinned_pool_bytes_ = 0;
    }
    pin_k = std::clamp(pin_k, 0, num_experts_);
    if (pin_k == 0) return true;

    pinned_pool_bytes_ = static_cast<size_t>(num_layers_) * pin_k * expert_bytes_;
    if (cudaHostAlloc(&pinned_pool_, pinned_pool_bytes_, cudaHostAllocDefault) != cudaSuccess) {
        err = "ScoutExpertStore: cudaHostAlloc failed for pinned_pool_";
        return false;
    }

    size_t cursor = 0;
    StoreStats dummy;
    std::vector<const uint8_t*> ptrs;
    for (int l = 0; l < num_layers_; ++l) {
        for (int off = 0; off < pin_k; off += 64) {
            int cnt = std::min(64, pin_k - off);
            std::vector<int> chunk(cnt);
            for (int i = 0; i < cnt; ++i) chunk[i] = off + i;
            if (!fetch_layer_experts(l, chunk, ptrs, dummy, err)) return false;
            for (int i = 0; i < cnt; ++i) {
                uint8_t* dst = pinned_pool_ + cursor;
                std::memcpy(dst, ptrs[i], expert_bytes_);
                pinned_map_[key_of(l, chunk[i])] = dst;
                cursor += expert_bytes_;
            }
        }
    }
    return true;
}

bool ScoutExpertStore::fetch_layer_experts(int layer, const std::vector<int>& expert_ids,
                                           std::vector<const uint8_t*>& out_ptrs,
                                           StoreStats& stats, std::string& err) {
    out_ptrs.resize(expert_ids.size(), nullptr);

    struct MissJob {
        size_t out_idx;
        const ExpertRecord* rec;
        uint8_t* stage_dst;
        uint8_t* io_bufs[3];
    };
    std::vector<MissJob> misses;
    misses.reserve(expert_ids.size());

    size_t io_cursor = 0;
    size_t stage_cursor = 0;

    // Group DirectFile requests by shard so each shard issues one submit_batch
    std::vector<std::vector<basalt::platform::ReadRequest>> per_shard_reqs(shards_.size());

    for (size_t i = 0; i < expert_ids.size(); ++i) {
        int e = expert_ids[i];
        auto it = pinned_map_.find(key_of(layer, e));
        if (it != pinned_map_.end()) {
            out_ptrs[i] = it->second;
            stats.ram_hits++;
            continue;
        }
        stats.nvme_misses++;
        const ExpertRecord& rec = records_[static_cast<size_t>(layer) * num_experts_ + e];
        MissJob job{};
        job.out_idx = i;
        job.rec = &rec;
        job.stage_dst = stage_pinned_ + stage_cursor;
        stage_cursor += expert_bytes_;

        const TensorSlice* slices[3] = {&rec.gate, &rec.up, &rec.down};
        for (int s = 0; s < 3; ++s) {
            if (slices[s]->nbytes == 0) {
                job.io_bufs[s] = nullptr;
                continue;
            }
            uint8_t* buf = io_scratch_ + io_cursor;
            io_cursor += align_up(slices[s]->aligned_len);
            job.io_bufs[s] = buf;
            basalt::platform::ReadRequest rq;
            rq.offset = slices[s]->aligned_off;
            rq.buffer = buf;
            rq.length = slices[s]->aligned_len;
            rq.tag = (static_cast<uint64_t>(misses.size()) << 2) | static_cast<uint64_t>(s);
            per_shard_reqs[slices[s]->shard_idx].push_back(rq);
            stats.nvme_bytes += slices[s]->aligned_len;
        }
        misses.push_back(job);
    }

    if (!misses.empty()) {
        double t0 = basalt::platform::now_us();
        for (size_t sid = 0; sid < shards_.size(); ++sid) {
            auto& reqs = per_shard_reqs[sid];
            if (reqs.empty()) continue;
            size_t accepted = shards_[sid].df->submit_batch(reqs.data(), reqs.size(), err);
            if (accepted != reqs.size()) return false;
        }
        // Drain completions across all shards
        std::vector<basalt::platform::Completion> comps(64);
        for (size_t sid = 0; sid < shards_.size(); ++sid) {
            size_t pending = per_shard_reqs[sid].size();
            while (pending > 0) {
                int n = shards_[sid].df->wait(comps.data(), static_cast<int>(comps.size()), -1);
                if (n < 0) {
                    err = "ScoutExpertStore: DirectFile::wait failed";
                    return false;
                }
                for (int c = 0; c < n; ++c) {
                    if (!comps[c].ok) {
                        err = "ScoutExpertStore: NVMe read error: " + basalt::platform::os_error_text(comps[c].os_error);
                        return false;
                    }
                }
                pending -= static_cast<size_t>(n);
            }
        }
        double t1 = basalt::platform::now_us();
        stats.nvme_ms += (t1 - t0) / 1000.0;

        // Pack exact unpadded BF16 bytes into pinned host staging buffer
        for (const auto& job : misses) {
            const TensorSlice* slices[3] = {&job.rec->gate, &job.rec->up, &job.rec->down};
            uint8_t* dst = job.stage_dst;
            for (int s = 0; s < 3; ++s) {
                if (slices[s]->nbytes == 0) continue;
                std::memcpy(dst, job.io_bufs[s] + slices[s]->lead_pad, slices[s]->nbytes);
                dst += slices[s]->nbytes;
            }
            out_ptrs[job.out_idx] = job.stage_dst;
        }
    }
    return true;
}

}  // namespace basalt::scout
