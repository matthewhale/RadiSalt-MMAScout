// Copyright (c) 2026 FlopSter Studios (borrowllm.com). All rights reserved.
// MMAScout — Proprietary pre-release; planned future open-source release by FlopSter Studios.
//
// include/basalt/scout/shared_kv_radix.hpp
// Gen 6: Cross-Session Shared Radix KV Cache with Dynamic Swarm Append & Refcounted Swarm GC.
//
// Upgrades Basalt's per-slot linear checkpoint chain into a content-addressed, multi-branch
// page table shared across all concurrent slots/threads:
//   1. Dynamic cross-thread append: when Agent A extends a conversation (e.g. tool output,
//      file read, shared plan), Agents B..Z bringing that same context back match and reuse
//      the exact physical VRAM KV pages with zero recompute.
//   2. 3-Tier page residency: active pages (refcount > 0) stay pinned in Tier 1 VRAM;
//      unreferenced warm pages demote to Tier 2 Pinned Host RAM (respecting a RAM reserve);
//      expired or finished-swarm pages are reclaimed by Swarm GC.
//   3. Swarm Garbage Collection: release_swarm(swarm_id) + gc_sweep(now_ns, ttl_ns) cleanly
//      reclaim all unreferenced pages when a swarm completes, guaranteeing zero leaked pages.
#pragma once

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace basalt::scout {

enum class KvTier : uint8_t {
    VRAM_HOT = 0,
    RAM_WARM = 1,
    FREED    = 2,
};

struct SharedKvConfig {
    uint32_t page_tokens       = 64;     // tokens per physical KV page
    uint32_t vram_page_budget  = 4096;   // e.g. 4096 * 64 = 262,144 tokens in Tier 1 VRAM
    uint32_t ram_page_budget   = 32768;  // e.g. 32768 * 64 = 2,097,152 tokens in Tier 2 Pinned RAM
    uint64_t idle_ttl_ns       = 60'000'000'000ULL; // 60s default idle GC TTL
    uint64_t bytes_per_page    = 460'800ULL;        // ~450 KB/page (64 tok @ NVFP4 KV on 35B MoE)
};

struct SharedKvPage {
    uint64_t hash         = 0;        // chained prefix hash: H(parent_hash, tokens[0..page_tokens])
    uint64_t parent_hash  = 0;
    uint32_t phys_page_id = 0;        // physical page index in Tier 1 VRAM or Tier 2 RAM
    uint32_t refcount     = 0;        // active concurrent slots currently attached to this page
    uint64_t last_used_ns = 0;
    uint64_t swarm_id     = 0;        // owning swarm (0 = global/standalone)
    uint32_t depth_pages  = 0;        // depth from root in pages
    KvTier   tier         = KvTier::VRAM_HOT;
    bool     pinned       = false;    // optional explicit root pin
};

struct KvLease {
    uint64_t lease_id          = 0;
    uint64_t swarm_id          = 0;
    uint32_t matched_pages     = 0;   // pages reused from shared radix (zero prefill!)
    uint32_t promoted_ram_pages = 0;  // pages promoted from Tier 2 RAM -> Tier 1 VRAM
    uint32_t newly_added_pages = 0;   // new pages dynamically appended to shared radix
    std::vector<uint64_t> page_hashes;
    std::vector<uint32_t> phys_page_ids;
};

struct SharedKvStats {
    uint32_t vram_pages_used    = 0;
    uint32_t ram_pages_used     = 0;
    uint32_t active_leases      = 0;
    uint32_t active_swarms      = 0;
    uint64_t total_page_hits    = 0;
    uint64_t total_ram_promotes = 0;
    uint64_t total_page_misses  = 0;
    uint64_t total_gc_reclaimed = 0;
    uint64_t total_ram_demoted  = 0;
};

class SharedKvRadixCache {
public:
    explicit SharedKvRadixCache(SharedKvConfig cfg = {});

    // Attach a session/thread to the deepest matching prefix in the shared radix tree and
    // dynamically append any new full pages from `tokens`. Increments refcount on all leased pages.
    KvLease acquire_and_append(
        uint64_t swarm_id,
        const int32_t* tokens,
        size_t n_tokens,
        uint64_t now_ns
    );

    // Dynamically extend an existing live lease with newly generated or tool-output tokens,
    // immediately making those new pages visible to all other parallel threads/agents!
    uint32_t extend_lease(
        KvLease& lease,
        const int32_t* all_tokens,
        size_t n_tokens,
        uint64_t now_ns
    );

    // Release a single session/slot lease (decrements refcounts; pages remain warm until GC).
    void release_lease(const KvLease& lease, uint64_t now_ns);

    // Archive a finished swarm from Tier 1 VRAM -> Tier 2 Pinned RAM so future swarms or
    // follow-up conversations can resume its shared KV context over fast PCIe DMA (0 prefill!).
    // Returns number of pages demoted to Tier 2 RAM.
    uint32_t archive_swarm(uint64_t swarm_id, uint64_t now_ns);

    // Swarm Garbage Collection: call when a swarm is permanently done. Immediately frees all
    // unreferenced (refcount == 0) pages owned by `swarm_id` across both Tier 1 VRAM and Tier 2 RAM!
    // Returns number of physical pages reclaimed.
    uint32_t release_swarm(uint64_t swarm_id, uint64_t now_ns);

    // Periodic / watermark GC sweep:
    //  1) Frees unreferenced pages whose idle age exceeds `idle_ttl_ns`.
    //  2) Demotes LRU unreferenced VRAM pages -> Tier 2 RAM if VRAM exceeds budget.
    //  3) Frees LRU unreferenced RAM pages if RAM exceeds budget.
    uint32_t gc_sweep(uint64_t now_ns);

    SharedKvStats stats() const;
    const SharedKvConfig& config() const { return cfg_; }

private:
    static uint64_t hash_page(uint64_t parent_hash, const int32_t* toks, uint32_t n);
    bool ensure_vram_capacity(uint32_t needed_pages, uint64_t now_ns);
    void ensure_ram_capacity(uint32_t needed_pages);
    uint32_t alloc_vram_page();
    uint32_t alloc_ram_page();
    void free_page_locked(const SharedKvPage& p);

    SharedKvConfig cfg_;
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, SharedKvPage> pages_;
    std::vector<uint32_t> free_vram_ids_;
    std::vector<uint32_t> free_ram_ids_;
    uint32_t next_vram_id_ = 0;
    uint32_t next_ram_id_  = 0;
    uint64_t next_lease_id_ = 1;
    std::unordered_set<uint64_t> active_lease_ids_;
    std::unordered_map<uint64_t, uint32_t> swarm_active_leases_;
    SharedKvStats stats_{};
};

} // namespace basalt::scout
