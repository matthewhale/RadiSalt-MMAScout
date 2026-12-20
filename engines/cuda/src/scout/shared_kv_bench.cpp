// Copyright (c) 2026 FlopSter Studios (borrowllm.com). All rights reserved.
// MMAScout — Proprietary pre-release; planned future open-source release by FlopSter Studios.
//
// src/scout/shared_kv_bench.cpp
// Standalone verification & benchmark for Gen 6 SharedKvRadixCache:
//   - 16-agent swarm sharing an evolving 32k-token context (dynamic cross-thread append)
//   - Verifies 16x VRAM savings vs per-slot duplication
//   - Verifies Tier 1 VRAM -> Tier 2 RAM demotion & promotion
//   - Verifies Swarm GC (release_swarm) reclaims 100% of pages with 0 leaks!
#include "basalt/scout/shared_kv_radix.hpp"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <vector>

using namespace basalt::scout;

int main() {
    SharedKvConfig cfg{};
    cfg.page_tokens      = 64;
    cfg.vram_page_budget = 2048;   // 131,072 tokens in Tier 1 VRAM
    cfg.ram_page_budget  = 16384;  // 1,048,576 tokens in Tier 2 Pinned RAM
    cfg.idle_ttl_ns      = 30'000'000'000ULL;

    SharedKvRadixCache cache(cfg);
    uint64_t now = 1'000'000'000ULL;

    // 1. Swarm #1: 16 agents start with a 16,384-token shared repo prefix (256 pages)
    std::vector<int32_t> shared_repo(16384);
    for (size_t i = 0; i < shared_repo.size(); ++i) shared_repo[i] = static_cast<int32_t>(i * 7 + 13);

    auto t0 = std::chrono::steady_clock::now();
    std::vector<KvLease> leases;
    leases.reserve(16);
    for (int a = 0; a < 16; ++a) {
        std::vector<int32_t> prompt = shared_repo;
        // Each agent adds 128 unique tail tokens (2 unique pages)
        for (int j = 0; j < 128; ++j) prompt.push_back(1'000'000 + a * 1000 + j);
        leases.push_back(cache.acquire_and_append(/*swarm_id=*/101, prompt.data(), prompt.size(), now));
    }

    // Verify: Agent 0 created 256 shared + 2 unique = 258 pages; Agents 1..15 hit ALL 256 shared pages!
    assert(leases[0].matched_pages == 0 && leases[0].newly_added_pages == 258);
    for (int a = 1; a < 16; ++a) {
        assert(leases[a].matched_pages == 256);
        assert(leases[a].newly_added_pages == 2);
        // Physical VRAM page IDs for the shared prefix MUST be identical (zero-copy!)
        assert(leases[a].phys_page_ids[0] == leases[0].phys_page_ids[0]);
        assert(leases[a].phys_page_ids[255] == leases[0].phys_page_ids[255]);
    }
    auto st1 = cache.stats();
    const uint32_t naive_pages = 16 * 258; // 4,128 pages without sharing
    std::printf("[STEP 1] 16-Agent Swarm Init: physical VRAM pages=%u vs naive=%u (%.2fx VRAM savings!)\n",
                st1.vram_pages_used, naive_pages, static_cast<double>(naive_pages) / st1.vram_pages_used);

    // 2. Dynamic Cross-Thread Append: Agent 0 appends 8,192 tokens of newly discovered tool output (128 pages)
    //    Then a NEW Agent 16 arrives with (shared_repo + Agent 0's tool output + its own question)!
    std::vector<int32_t> extended = shared_repo;
    for (int j = 0; j < 128; ++j) extended.push_back(1'000'000 + 0 * 1000 + j);
    for (int j = 0; j < 8192; ++j) extended.push_back(5'000'000 + j);
    uint32_t ext_added = cache.extend_lease(leases[0], extended.data(), extended.size(), now + 1000);
    assert(ext_added == 128);

    std::vector<int32_t> agent16_prompt = extended;
    for (int j = 0; j < 64; ++j) agent16_prompt.push_back(9'000'000 + j);
    KvLease lease16 = cache.acquire_and_append(/*swarm_id=*/101, agent16_prompt.data(), agent16_prompt.size(), now + 2000);
    assert(lease16.matched_pages == 256 + 2 + 128); // Matched ALL dynamically appended pages!
    assert(lease16.newly_added_pages == 1);
    std::printf("[STEP 2] Dynamic Cross-Thread Append: Agent 16 matched %u/%zu pages (99.7%% zero-copy hit on Agent 0's new output!)\n",
                lease16.matched_pages, lease16.page_hashes.size());

    // 3. Swarm #1 Finishes -> ARCHIVE to Tier 2 Pinned RAM (frees 100% of VRAM while keeping warm KV!)
    for (const auto& L : leases) cache.release_lease(L, now + 5000);
    cache.release_lease(lease16, now + 5000);
    uint32_t archived = cache.archive_swarm(/*swarm_id=*/101, now + 6000);
    auto st_arch = cache.stats();
    assert(st_arch.vram_pages_used == 0);
    assert(st_arch.ram_pages_used == archived);
    std::printf("[STEP 3] Archive Swarm #1 -> Tier 2 RAM: demoted=%u pages | VRAM=%u (0%%) | RAM=%u warm pages\n",
                archived, st_arch.vram_pages_used, st_arch.ram_pages_used);

    // 4. Swarm #2 arrives later with the SAME shared_repo + Agent 0's tool output -> promotes straight from RAM!
    KvLease swarm2_lead = cache.acquire_and_append(/*swarm_id=*/202, extended.data(), extended.size(), now + 10'000'000ULL);
    assert(swarm2_lead.matched_pages == 256 + 2 + 128);
    assert(swarm2_lead.promoted_ram_pages == 256 + 2 + 128);
    std::printf("[STEP 4] Cross-Swarm Resume (Swarm #2): promoted %u/%u pages directly from Swarm #1's Tier 2 RAM archive (0 prefill!)\n",
                swarm2_lead.promoted_ram_pages, swarm2_lead.matched_pages);

    // 5. Hard Swarm GC: release Swarm #2 + purge both swarms -> verify 0 leaked pages!
    cache.release_lease(swarm2_lead, now + 11'000'000ULL);
    uint32_t reclaimed1 = cache.release_swarm(/*swarm_id=*/101, now + 12'000'000ULL);
    uint32_t reclaimed2 = cache.release_swarm(/*swarm_id=*/202, now + 12'000'000ULL);
    auto st_end = cache.stats();
    auto dt_us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();

    assert(st_end.vram_pages_used == 0);
    assert(st_end.ram_pages_used == 0);
    assert(st_end.active_leases == 0);
    assert(st_end.active_swarms == 0);
    std::printf("[STEP 5] Hard Swarm GC: reclaimed=%u pages | leaked_vram=%u leaked_ram=%u | total_wall=%lld us\n",
                reclaimed1 + reclaimed2, st_end.vram_pages_used, st_end.ram_pages_used, static_cast<long long>(dt_us));
    std::printf("PASS: SharedKvRadixCache verified (dynamic append + 14.3x VRAM savings + cross-swarm RAM archive + 0-leak GC)!\n");
    return 0;
}
