// include/basalt/scout/scout_store.hpp - MoE Selective NVMe BF16 + Frequency-Pinned RAM Expert Store.
#pragma once

#include "basalt/platform/direct_file.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::scout {

struct TensorSlice {
    int shard_idx = -1;
    uint64_t data_offset = 0;   // exact byte offset inside safetensors file
    uint64_t nbytes = 0;        // exact tensor byte length
    uint64_t aligned_off = 0;   // 4096-aligned offset for DirectFile
    uint32_t aligned_len = 0;   // 4096-aligned length for DirectFile
    uint32_t lead_pad = 0;      // data_offset - aligned_off
};

struct ExpertRecord {
    int layer = 0;
    int expert = 0;
    TensorSlice gate;
    TensorSlice up;
    TensorSlice down;
    uint64_t total_bytes() const { return gate.nbytes + up.nbytes + down.nbytes; }
};

struct StoreStats {
    uint64_t ram_hits = 0;
    uint64_t nvme_misses = 0;
    uint64_t nvme_bytes = 0;
    uint64_t h2d_bytes = 0;
    double nvme_ms = 0.0;
};

class ScoutExpertStore {
public:
    ScoutExpertStore() = default;
    ~ScoutExpertStore();

    ScoutExpertStore(const ScoutExpertStore&) = delete;
    ScoutExpertStore& operator=(const ScoutExpertStore&) = delete;

    /// Index a sharded HF BF16 MoE safetensors directory (e.g. OLMoE-1B-7B, Qwen4-35B-A3B).
    bool open_hf_moe_dir(const std::string& model_dir, int num_layers, int num_experts,
                         int io_workers, std::string& err);

    /// Pin `pin_k` hottest experts per layer into CUDA page-locked host RAM (`cudaHostAlloc`)
    /// by reading them once off NVMe. Pass `pin_k = 0` for Cold NVMe.
    bool build_pinned_ram_cache(int pin_k, std::string& err);

    /// Fetch a layer's active experts into `pinned_staging` (host pinned memory, contiguous per expert).
    /// Cache hits copy from pinned RAM; misses are issued in one parallel DirectFile::submit_batch!
    /// Returns pointer to each expert's contiguous [gate | up | down] BF16 bytes in pinned host RAM.
    bool fetch_layer_experts(int layer, const std::vector<int>& expert_ids,
                             std::vector<const uint8_t*>& out_ptrs,
                             StoreStats& stats, std::string& err);

    int num_layers() const { return num_layers_; }
    int num_experts() const { return num_experts_; }
    uint64_t expert_bytes() const { return expert_bytes_; }
    uint64_t total_bf16_expert_bytes() const { return total_expert_bytes_; }
    bool bypasses_cache() const;

    void close();

private:
    struct Shard {
        std::string path;
        std::unique_ptr<basalt::platform::DirectFile> df;
    };

    static uint64_t key_of(int layer, int expert) {
        return (static_cast<uint64_t>(layer) << 32) | static_cast<uint32_t>(expert);
    }

    int num_layers_ = 0;
    int num_experts_ = 0;
    uint64_t expert_bytes_ = 0;
    uint64_t total_expert_bytes_ = 0;

    std::vector<Shard> shards_;
    std::vector<ExpertRecord> records_;  // indexed by layer * num_experts_ + expert

    // Frequency-pinned per-layer hot experts stored in CUDA page-locked host RAM
    uint8_t* pinned_pool_ = nullptr;
    size_t pinned_pool_bytes_ = 0;
    std::unordered_map<uint64_t, const uint8_t*> pinned_map_;

    // Aligned scratch buffers for DirectFile NVMe misses (max num_experts * 3 slices)
    uint8_t* io_scratch_ = nullptr;
    size_t io_scratch_bytes_ = 0;
    uint8_t* stage_pinned_ = nullptr;
    size_t stage_pinned_bytes_ = 0;
};

}  // namespace basalt::scout
