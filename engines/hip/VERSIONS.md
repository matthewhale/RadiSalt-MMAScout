# MMAScout-Strix-Halo versions

Each feature layer that was built and measured gets its own version. Earlier logs may still show an older label; the score files below are the record.

| Version | Feature | Status | Score file |
|---|---|---|---|
| 0.7.0 | Hybrid port: INT8/BF16 attention, 4-bit routed experts, k8v4 KV, DFlash2 K=7, Win32 DirectIO | Measured | `bench_full_mmascout_k8v4_k7.json` |
| 0.8.0 | Intelligence context: 131072 context, AIME 2026 max tokens 120000 | Partial, 10/30 | `benches/lb-aime2026-mmascout-qwen4-k8v4-k7.json` |
| 0.9.0 | Concurrency: 8 sequences, 262144 context | Measured; short shared prompts did not hit | `logs/conc-eval-20261219-131728.log`, `logs/conc-eval-20261219-132007.log`, `logs/conc-eval-20261219-131909.log` |
| 0.10.0 | Swarm KV: shared charter reuse, additive match, garbage collection, save and reload | Pass | `benches/scores-v0.10.0-swarm-kv.json` |

The passing swarm run was executed while the windows still said 0.8.0. That run is filed here as 0.10.0.
