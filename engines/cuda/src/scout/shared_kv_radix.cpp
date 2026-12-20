// Copyright (c) 2026 FlopSter Studios (borrowllm.com). All rights reserved.
// MMAScout — Proprietary pre-release; planned future open-source release by FlopSter Studios.
//
// src/scout/shared_kv_radix.cpp
// Gen 6: Cross-Session Shared Radix KV Cache with Dynamic Swarm Append & Refcounted Swarm GC.
#include "basalt/scout/shared_kv_radix.hpp"

#include <algorithm>

namespace basalt::scout {

SharedKvRadixCache::SharedKvRadixCache(SharedKvConfig cfg) : cfg_(cfg) {}

// Fast 64-bit SplitMix64 / FNV-1a chained hash over (parent_hash, tokens[0..n))
uint64_t SharedKvRadixCache::hash_page(uint64_t parent_hash, const int32_t* toks, uint32_t n) {
    uint64_t h = parent_hash ^ 0x9E3779B97F4A7C15ULL;
    for (uint32_t i = 0; i < n; ++i) {
        uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(toks[i])) + 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        h ^= (x ^ (x >> 31)) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    }
    return h ? h : 1ULL;
}

uint32_t SharedKvRadixCache::alloc_vram_page() {
    if (!free_vram_ids_.empty()) {
        uint32_t id = free_vram_ids_.back();
        free_vram_ids_.pop_back();
        stats_.vram_pages_used++;
        return id;
    }
    stats_.vram_pages_used++;
    return next_vram_id_++;
}

uint32_t SharedKvRadixCache::alloc_ram_page() {
    if (!free_ram_ids_.empty()) {
        uint32_t id = free_ram_ids_.back();
        free_ram_ids_.pop_back();
        stats_.ram_pages_used++;
        return id;
    }
    stats_.ram_pages_used++;
    return next_ram_id_++;
}

void SharedKvRadixCache::free_page_locked(const SharedKvPage& p) {
    if (p.tier == KvTier::VRAM_HOT) {
        free_vram_ids_.push_back(p.phys_page_id);
        if (stats_.vram_pages_used > 0) stats_.vram_pages_used--;
    } else if (p.tier == KvTier::RAM_WARM) {
        free_ram_ids_.push_back(p.phys_page_id);
        if (stats_.ram_pages_used > 0) stats_.ram_pages_used--;
    }
    stats_.total_gc_reclaimed++;
}

void SharedKvRadixCache::ensure_ram_capacity(uint32_t needed_pages) {
    if (stats_.ram_pages_used + needed_pages <= cfg_.ram_page_budget) return;
    // Collect unreferenced RAM pages sorted by oldest last_used_ns
    std::vector<std::pair<uint64_t, uint64_t>> victims;
    victims.reserve(pages_.size());
    for (const auto& kv : pages_) {
        const auto& p = kv.second;
        if (p.tier == KvTier::RAM_WARM && p.refcount == 0 && !p.pinned) {
            victims.emplace_back(p.last_used_ns, p.hash);
        }
    }
    std::sort(victims.begin(), victims.end());
    for (const auto& v : victims) {
        if (stats_.ram_pages_used + needed_pages <= cfg_.ram_page_budget) break;
        auto it = pages_.find(v.second);
        if (it != pages_.end()) {
            free_page_locked(it->second);
            pages_.erase(it);
        }
    }
}

bool SharedKvRadixCache::ensure_vram_capacity(uint32_t needed_pages, uint64_t /*now_ns*/) {
    if (stats_.vram_pages_used + needed_pages <= cfg_.vram_page_budget) return true;
    // Demote LRU unreferenced VRAM pages -> Tier 2 Pinned RAM (or free if RAM budget is 0)
    std::vector<std::pair<uint64_t, uint64_t>> victims;
    victims.reserve(pages_.size());
    for (const auto& kv : pages_) {
        const auto& p = kv.second;
        if (p.tier == KvTier::VRAM_HOT && p.refcount == 0 && !p.pinned) {
            victims.emplace_back(p.last_used_ns, p.hash);
        }
    }
    std::sort(victims.begin(), victims.end());
    for (const auto& v : victims) {
        if (stats_.vram_pages_used + needed_pages <= cfg_.vram_page_budget) break;
        auto it = pages_.find(v.second);
        if (it == pages_.end()) continue;
        if (cfg_.ram_page_budget > 0) {
            ensure_ram_capacity(1);
            free_vram_ids_.push_back(it->second.phys_page_id);
            if (stats_.vram_pages_used > 0) stats_.vram_pages_used--;
            it->second.phys_page_id = alloc_ram_page();
            it->second.tier = KvTier::RAM_WARM;
            stats_.total_ram_demoted++;
        } else {
            free_page_locked(it->second);
            pages_.erase(it);
        }
    }
    return (stats_.vram_pages_used + needed_pages <= cfg_.vram_page_budget);
}

KvLease SharedKvRadixCache::acquire_and_append(
    uint64_t swarm_id,
    const int32_t* tokens,
    size_t n_tokens,
    uint64_t now_ns
) {
    std::lock_guard<std::mutex> lk(mu_);
    KvLease lease{};
    lease.lease_id = next_lease_id_++;
    lease.swarm_id = swarm_id;
    active_lease_ids_.insert(lease.lease_id);
    if (swarm_id != 0) swarm_active_leases_[swarm_id]++;

    const uint32_t n_pages = static_cast<uint32_t>(n_tokens / cfg_.page_tokens);
    lease.page_hashes.reserve(n_pages);
    lease.phys_page_ids.reserve(n_pages);

    uint64_t parent_h = 0;
    for (uint32_t p_idx = 0; p_idx < n_pages; ++p_idx) {
        uint64_t h = hash_page(parent_h, tokens + static_cast<size_t>(p_idx) * cfg_.page_tokens, cfg_.page_tokens);
        auto it = pages_.find(h);
        if (it != pages_.end()) {
            SharedKvPage& pg = it->second;
            if (pg.tier == KvTier::RAM_WARM) {
                // Promote warm page from Tier 2 Pinned RAM -> Tier 1 VRAM
                ensure_vram_capacity(1, now_ns);
                free_ram_ids_.push_back(pg.phys_page_id);
                if (stats_.ram_pages_used > 0) stats_.ram_pages_used--;
                pg.phys_page_id = alloc_vram_page();
                pg.tier = KvTier::VRAM_HOT;
                lease.promoted_ram_pages++;
                stats_.total_ram_promotes++;
            }
            pg.refcount++;
            pg.last_used_ns = now_ns;
            lease.matched_pages++;
            stats_.total_page_hits++;
            lease.page_hashes.push_back(h);
            lease.phys_page_ids.push_back(pg.phys_page_id);
        } else {
            ensure_vram_capacity(1, now_ns);
            SharedKvPage pg{};
            pg.hash         = h;
            pg.parent_hash  = parent_h;
            pg.phys_page_id = alloc_vram_page();
            pg.refcount     = 1;
            pg.last_used_ns = now_ns;
            pg.swarm_id     = swarm_id;
            pg.depth_pages  = p_idx;
            pg.tier         = KvTier::VRAM_HOT;
            pages_.emplace(h, pg);
            lease.newly_added_pages++;
            stats_.total_page_misses++;
            lease.page_hashes.push_back(h);
            lease.phys_page_ids.push_back(pg.phys_page_id);
        }
        parent_h = h;
    }

    stats_.active_leases = static_cast<uint32_t>(active_lease_ids_.size());
    stats_.active_swarms = static_cast<uint32_t>(swarm_active_leases_.size());
    return lease;
}

uint32_t SharedKvRadixCache::extend_lease(
    KvLease& lease,
    const int32_t* all_tokens,
    size_t n_tokens,
    uint64_t now_ns
) {
    std::lock_guard<std::mutex> lk(mu_);
    const uint32_t cur_pages = static_cast<uint32_t>(lease.page_hashes.size());
    const uint32_t tot_pages = static_cast<uint32_t>(n_tokens / cfg_.page_tokens);
    if (tot_pages <= cur_pages) return 0;

    uint64_t parent_h = cur_pages > 0 ? lease.page_hashes.back() : 0;
    uint32_t added = 0;
    for (uint32_t p_idx = cur_pages; p_idx < tot_pages; ++p_idx) {
        uint64_t h = hash_page(parent_h, all_tokens + static_cast<size_t>(p_idx) * cfg_.page_tokens, cfg_.page_tokens);
        auto it = pages_.find(h);
        if (it != pages_.end()) {
            SharedKvPage& pg = it->second;
            if (pg.tier == KvTier::RAM_WARM) {
                ensure_vram_capacity(1, now_ns);
                free_ram_ids_.push_back(pg.phys_page_id);
                if (stats_.ram_pages_used > 0) stats_.ram_pages_used--;
                pg.phys_page_id = alloc_vram_page();
                pg.tier = KvTier::VRAM_HOT;
                lease.promoted_ram_pages++;
                stats_.total_ram_promotes++;
            }
            pg.refcount++;
            pg.last_used_ns = now_ns;
            lease.matched_pages++;
            stats_.total_page_hits++;
            lease.page_hashes.push_back(h);
            lease.phys_page_ids.push_back(pg.phys_page_id);
        } else {
            ensure_vram_capacity(1, now_ns);
            SharedKvPage pg{};
            pg.hash         = h;
            pg.parent_hash  = parent_h;
            pg.phys_page_id = alloc_vram_page();
            pg.refcount     = 1;
            pg.last_used_ns = now_ns;
            pg.swarm_id     = lease.swarm_id;
            pg.depth_pages  = p_idx;
            pg.tier         = KvTier::VRAM_HOT;
            pages_.emplace(h, pg);
            lease.newly_added_pages++;
            stats_.total_page_misses++;
            lease.page_hashes.push_back(h);
            lease.phys_page_ids.push_back(pg.phys_page_id);
        }
        parent_h = h;
        added++;
    }
    return added;
}

void SharedKvRadixCache::release_lease(const KvLease& lease, uint64_t now_ns) {
    std::lock_guard<std::mutex> lk(mu_);
    for (uint64_t h : lease.page_hashes) {
        auto it = pages_.find(h);
        if (it != pages_.end()) {
            if (it->second.refcount > 0) it->second.refcount--;
            it->second.last_used_ns = now_ns;
        }
    }
    active_lease_ids_.erase(lease.lease_id);
    if (lease.swarm_id != 0) {
        auto sit = swarm_active_leases_.find(lease.swarm_id);
        if (sit != swarm_active_leases_.end()) {
            if (sit->second <= 1) swarm_active_leases_.erase(sit);
            else sit->second--;
        }
    }
    stats_.active_leases = static_cast<uint32_t>(active_lease_ids_.size());
    stats_.active_swarms = static_cast<uint32_t>(swarm_active_leases_.size());
}

uint32_t SharedKvRadixCache::archive_swarm(uint64_t swarm_id, uint64_t now_ns) {
    std::lock_guard<std::mutex> lk(mu_);
    uint32_t demoted = 0;
    for (auto& kv : pages_) {
        SharedKvPage& p = kv.second;
        if (p.swarm_id == swarm_id && p.refcount == 0 && p.tier == KvTier::VRAM_HOT) {
            if (cfg_.ram_page_budget > 0) {
                ensure_ram_capacity(1);
                free_vram_ids_.push_back(p.phys_page_id);
                if (stats_.vram_pages_used > 0) stats_.vram_pages_used--;
                p.phys_page_id = alloc_ram_page();
                p.tier = KvTier::RAM_WARM;
                p.last_used_ns = now_ns;
                stats_.total_ram_demoted++;
                demoted++;
            }
        }
    }
    return demoted;
}

uint32_t SharedKvRadixCache::release_swarm(uint64_t swarm_id, uint64_t /*now_ns*/) {
    std::lock_guard<std::mutex> lk(mu_);
    uint32_t reclaimed = 0;
    for (auto it = pages_.begin(); it != pages_.end(); ) {
        if (it->second.swarm_id == swarm_id && it->second.refcount == 0 && !it->second.pinned) {
            free_page_locked(it->second);
            it = pages_.erase(it);
            reclaimed++;
        } else {
            ++it;
        }
    }
    swarm_active_leases_.erase(swarm_id);
    stats_.active_swarms = static_cast<uint32_t>(swarm_active_leases_.size());
    return reclaimed;
}

uint32_t SharedKvRadixCache::gc_sweep(uint64_t now_ns) {
    std::lock_guard<std::mutex> lk(mu_);
    uint32_t reclaimed = 0;
    for (auto it = pages_.begin(); it != pages_.end(); ) {
        const auto& p = it->second;
        const bool expired = (now_ns > p.last_used_ns) && ((now_ns - p.last_used_ns) >= cfg_.idle_ttl_ns);
        if (p.refcount == 0 && !p.pinned && expired) {
            free_page_locked(p);
            it = pages_.erase(it);
            reclaimed++;
        } else {
            ++it;
        }
    }
    ensure_vram_capacity(0, now_ns);
    ensure_ram_capacity(0);
    return reclaimed;
}

SharedKvStats SharedKvRadixCache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

} // namespace basalt::scout
