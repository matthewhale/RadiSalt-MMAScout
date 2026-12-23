# Strix Halo testing data

Snapshot: 2026-12-23 11:08 EST (2026-12-23 16:08 UTC)

This file is the ingest dataset for the MMAScout dashboard agent. Read the JSON block at the bottom. Publish only rows with `"publish": true`. Do not turn a truncated or unfinished run into a score.

Target page: https://matthewhale.github.io/RadiSalt-MMAScout/

## Machine

| Field | Value |
| --- | --- |
| Hardware id | `strix-halo-128g` |
| Label | AMD Strix Halo 128G Unified |
| CPU / GPU | Ryzen AI Max+ 395, Radeon 8060S, gfx1151 |
| Engine | Radiance HIP (.rad), radiance 2.10.1 |
| Context used for these serves | 131072 |
| Comparison hardware already on the dashboard | RTX 5060 Ti 16G + 64G RAM |

## What is happening now

Nano 1F3B BF16 finished its bench. Throughput is 10.7 / 31.68 tok/s. Unified memory is 53,544.2 MiB. Average RAPL package power across throughput and the gauntlet is 113.45 W. The Hard Gauntlet hit 120,000 tokens with empty content and is unscored. Do not publish 0/8.

Flash IQ1_S is converted and serving with a disk tier. The rad pack is 109.59 GiB. A fully resident load failed: 9.22 GiB of experts did not fit. With `weights-disk-tier` and a 2 GiB host pool, the server holds 77.12 GiB and reads 11.10 GiB of experts from the NVMe pack. A 64-token decode took 873.5 s, 0.073 tok/s including a 28.9 s first token. All 64 tokens were reasoning, and content stayed empty. The standard 1-slot/4-slot bench and the Hard Gauntlet were not run at this rate. MXFP4 2L and 1F3B bookend GGUFs are split and not converted. Full MXFP4 Flash is about 233 GB and does not fit.

Qwen4 BF16-DF2 finished. The resident n-gram pin failed a later 320 KiB allocation, so this serve reads the 38.15 GiB n-gram table from disk. Throughput is 46.88 / 105.57 tok/s. Unified memory is 78,789.2 MiB. Average RAPL package power is 94.98 W. The Hard Gauntlet finished and scored 8/8 in 21,951 tokens. DF2 unified memory was remeasured at 51,809.3 MiB.

Qwen3.8-Flash-Next I4I8 loads with i8 KV and the 47.68 GiB n-gram table on disk. k8v4 was rejected for head_dim 256 and gqa 12. Throughput is 23.74 tok/s on one slot. The warm 4-slot run returned 909 tokens at 77.89 tok/s. Unified memory is 80,294.3 MiB. Average RAPL package power is 105.78 W. The first Hard Gauntlet hit 49,152 tokens with empty content and was unscored. The 120,000-token rerun finished in 49,290 tokens and scored 8/8. Do not publish the capped run as 0/8.

Flash-Next mega-context passed. A 120,004-token needle returned the key in 82.13 s. A 247,992-token needle returned the key in 202.02 s at context 262144.

Terminal-Bench 2.0 slice on DF2 finished 2 tasks in 45m 47s. `bn-fit-modify` passed. `adaptive-rejection-sampler` hit AgentTimeoutError. Mean reward is 0.5. This is a slice, not a full Terminal-Bench score. DF2 is still serving.

Flash MXFP4 bookend packs are still split and not converted.

## Publish these

### Throughput, memory, watts

| Pack | 1-slot tok/s | 4-slot tok/s | Pack GiB | Memory | RAPL package W | Context | Publish |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| Qwen4-35B-A3B MMAScout DF2 | 184.33 | 443.4 | 39.58 | 51,809.3 MiB unified (46,692.8 dedicated + 5,116.5 shared). Server held 44.00 GiB. | 119.35 | 131072 | Yes |
| Qwen4-35B-A3B W4NL-I8 | 39.95 | 131.36 | 38.12 | 50,566.9 MiB unified (45,583.3 dedicated + 4,983.6 shared) | 95.74 | 131072 | Yes. Speculation was off because this pack has no draft head. |
| Qwen4-35B-A3B BF16-DF2, n-gram on disk | 46.88 | 105.57 | 104.88 | 78,789.2 MiB unified (65,057.6 dedicated + 13,731.6 shared). Server held 70.50 GiB. | 94.98 | 131072 | Yes. 4-slot is the warm remeasure of 1,024 tokens. The first 4-slot run returned 854 tokens at 71.69 tok/s. |
| Qwen3.8-Flash-Next I4I8, i8 KV, n-gram on disk | 23.74 | 77.89 | 111.18 | 80,294.3 MiB unified (65,100.0 dedicated + 15,194.3 shared). Server held 70.12 GiB. | 105.78 | 131072 | Yes. 4-slot returned 909 tokens, not 1,024. Gauntlet score is from the 120,000-token rerun. |
| NemoChonk Nano IQ1_S + 2L BF16 bookends | 11.45 | 31.15 | 46.58 | 53,553.8 MiB unified (51,120.1 dedicated + 2,433.7 shared) | 115.35 | 131072 | Yes |
| NemoChonk Nano IQ1_S + 1F3B BF16 bookends | 10.7 | 31.68 | 46.58 | 53,544.2 MiB unified (51,129.5 dedicated + 2,414.7 shared) | 113.45 | 131072 | Yes for speed, memory, and watts. Gauntlet is unscored. |
| NemoChonk Flash 422B IQ1_S, disk tier | 0.073 | not measured | 109.59 | Loaded sample 85,853 MiB unified (64,977 dedicated + 20,876 shared). Server held 77.12 GiB. | not measured | 131072 | Publish only as a disk-tier decode sample, not as the standard bench. 4-slot was not served. |

CUDA baseline already on the dashboard, for comparison only:

| Pack | Hardware | 1-slot tok/s | 4-slot tok/s |
| --- | --- | ---: | ---: |
| Mistral-5-Nano IQ2_XS + 2L MXFP4 | RTX 5060 Ti | 95.0 | 204.0 |
| Qwen4-35B NVFP4 + 2L MXFP8 | RTX 5060 Ti | 136.6 | 250.1 |

### Hard Gauntlet vs frontier

Same 8-question prompt. A score is valid only when the model finished an answer.

| Model | Provider | Score | Valid | Notes |
| --- | --- | ---: | --- | --- |
| Claude Opus 5.6 (High) | Anthropic | 8/8 | yes | Already on the dashboard |
| Claude Sonnet 5.6 (High) | Anthropic | 8/8 | yes | Already on the dashboard |
| DeepSeek V4.1 Flash (High) | Open-Weight | 8/8 | yes | Already on the dashboard |
| Google Gemini 4 Neon (High) | Google | 8/8 | yes | Already on the dashboard |
| OpenAI GPT-6.3 Astra (High) | OpenAI | 7/8 | yes | Already on the dashboard |
| xAI Grok 4.7 (High) | xAI | 7/8 | yes | Already on the dashboard |
| MMAScout Mistral-5-Nano IQ2_XS+2L | RTX 5060 Ti | 3/8 | yes | Already on the dashboard. Failed Q1, Q4, Q6, Q7 |
| Strix Halo Qwen4 MMAScout DF2 | Strix Halo | 6/8 | yes | Finished in 21,083 tokens. Failed Q3 and Q6. Source: `strix_halo_qwen4_df2.json` |
| Strix Halo Qwen4 W4NL-I8 | Strix Halo | 8/8 | yes | Finished in 21,469 tokens. All eight checks passed. Source: `strix_halo_qwen4_w4nl_i8.json` |
| Strix Halo Qwen4 BF16-DF2 | Strix Halo | 8/8 | yes | Finished in 21,951 tokens. All eight checks passed. Source: `strix_halo_qwen4_bf16_df2.json` |
| Strix Halo Qwen3.8-Flash-Next I4I8 | Strix Halo | 8/8 | yes | Finished in 49,290 tokens after the 49,152 cap cut off reasoning. Source: `strix_halo_qwen38_flash_next_i4i8.json` |
| Strix Halo NemoChonk Nano 2L BF16 | Strix Halo | unscored | no | 49,152-token run and 120,000-token rerun both hit the cap with empty content. Do not publish 0/8. |
| Strix Halo NemoChonk Nano 1F3B BF16 | Strix Halo | unscored | no | 120,000-token run hit the cap with empty content after 12,744 s. Do not publish 0/8. |

DF2 question results: Q1 pass, Q2 pass, Q3 fail, Q4 pass, Q5 pass, Q6 fail, Q7 pass, Q8 pass.

### AA v5.0.2

| Pack | Effort | Suite | Result | Publish |
| --- | --- | --- | --- | --- |
| Qwen4 MMAScout DF2 | none | LiveCodeBench v5, 30 problems | 10/30 = 33.3% | Yes, and label effort `none`. This is a finished run, weaker than the truncated xhigh partial. |
| Qwen4 MMAScout DF2 | xhigh | SimpleQA-100, HLE-Diamond-60, LiveCodeBench v5-30, CritPt-15 | Partial file only | No. Saved as `strix_halo_qwen4_df2_aa_xhigh_truncated.json`. Do not publish 16/30 LCB, 3/60 HLE, 5/100 SimpleQA, or 0/15 CritPt as intelligence scores. |

CUDA Mistral-5 IQ2_XS+2L AA already on the dashboard, for comparison: SimpleQA non-hallucination 86.0%, LiveCodeBench v5 56.2%, AIME 2025-I 85.7%, CritPt compile 8/8.

## Do not publish

- Any gauntlet with `finish_reason: length` and empty content.
- `strix_halo_qwen4_df2_cap16384.json`: 0/8 because the 16,384-token cap was spent entirely in reasoning.
- DF2 unified memory from `gpu_shared_mib` 5094.8.
- Nano 2L gauntlet rerun watts 112.92 as a throughput-run wattage. The throughput run is 115.35 W.
- Flash IQ1 as a standard 1-slot/4-slot result. The 0.073 tok/s figure is one 64-token disk-tier sample.
- Flash bookend packs as benchmarked. They are split, not converted.
- The idle RAPL sample of 44.33 W after the Flash decode. That is not a bench wattage.

## Source files

- `benchmarks/results/strix_halo_qwen4_df2.json`
- `benchmarks/results/strix_halo_qwen4_df2_aa.json`
- `benchmarks/results/strix_halo_qwen4_df2_aa_xhigh_truncated.json`
- `benchmarks/results/strix_halo_qwen4_df2_cap16384.json`
- `benchmarks/results/strix_halo_nemochonk_2l_bf16.json`
- `benchmarks/results/strix_halo_nemochonk_2l_bf16_gauntlet.json`
- `benchmarks/results/frontier_hard_gauntlet.json`
- `benchmarks/results/strix_halo_nemochonk_1f3b_bf16.json`
- `benchmarks/results/strix_halo_nemochonk_flash_iq1.json`
- `benchmarks/results/strix_halo_qwen4_w4nl_i8.json`
- `benchmarks/results/strix_halo_qwen4_bf16_df2.json`
- `benchmarks/results/strix_halo_qwen38_flash_next_i4i8.json`
- `benchmarks/results/strix_halo_qwen38_flash_next_i4i8_cap49152.json`
- `benchmarks/results/strix_halo_qwen38_flash_next_megactx.json`
- `benchmarks/results/strix_halo_qwen38_flash_next_megactx_256k.json`
- `benchmarks/results/strix_halo_qwen4_df2_terminal_bench_2t.json`

## Ingest JSON

```json
{
  "schema": 2,
  "snapshot_utc": "2026-12-23T16:08:00Z",
  "dashboard": "https://matthewhale.github.io/RadiSalt-MMAScout/",
  "hw": "strix-halo-128g",
  "hwLabel": "AMD Strix Halo 128G Unified",
  "engine": "Radiance HIP (.rad)",
  "engine_version": "2.10.1",
  "rules": [
    "Publish only records with publish true.",
    "A Hard Gauntlet score is valid only after the model finishes an answer.",
    "A length stop with empty content is unscored, not 0/8.",
    "Do not publish truncated AA xhigh scores as intelligence.",
    "DF2 unified memory is the remeasured dedicated-plus-shared total."
  ],
  "live": {
    "model": "qwen4-35b-a3b-mmascout-df2",
    "status": "Terminal-Bench 2-task slice finished; DF2 still loaded",
    "endpoint": "http://127.0.0.1:8095/v1"
  },
  "throughput": [
    {
      "id": "strix-qwen4-df2",
      "publish": false,
      "label": "Strix Halo Qwen4-35B-A3B MMAScout DF2",
      "family": "qwen4-35b",
      "pack_gib": 39.58,
      "context": 131072,
      "tps1": 184.33,
      "tps4": 443.4,
      "watts": 119.35,
      "kv": "k8v4",
      "unified_mib": 51809.3,
      "memory_publish": true,
      "source": "benchmarks/results/strix_halo_qwen4_df2.json",
      "measured": "2026-12-22",
      "thinking": "off",
      "prefill_tps": null,
      "load_s": null,
      "ram_mib": null,
      "vram_mib": 51809.3,
      "settings": "k8v4",
      "note": "Speed sample used effort none, so it is not published."
    },
    {
      "id": "strix-qwen4-w4nl-i8",
      "publish": false,
      "label": "Strix Halo Qwen4-35B-A3B W4NL-I8",
      "family": "qwen4-35b",
      "pack_gib": 38.12,
      "context": 131072,
      "tps1": 39.95,
      "tps4": 131.36,
      "watts": 95.74,
      "unified_mib": 50566.9,
      "kv": "k8v4",
      "speculation": "off, container has no draft head",
      "source": "benchmarks/results/strix_halo_qwen4_w4nl_i8.json",
      "measured": "2026-12-23",
      "thinking": "off",
      "prefill_tps": null,
      "load_s": null,
      "ram_mib": null,
      "vram_mib": 50566.9,
      "settings": "k8v4",
      "note": "Speed sample used effort none, so it is not published."
    },
    {
      "id": "strix-qwen4-bf16-df2",
      "publish": false,
      "label": "Strix Halo Qwen4-35B-A3B BF16-DF2, n-gram on disk",
      "family": "qwen4-35b",
      "pack_gib": 104.88,
      "context": 131072,
      "tps1": 46.88,
      "tps4": 105.57,
      "watts": 94.98,
      "unified_mib": 78789.2,
      "kv": "k8v4",
      "ngram_placement": "disk",
      "source": "benchmarks/results/strix_halo_qwen4_bf16_df2.json",
      "measured": "2026-12-23",
      "thinking": "off",
      "prefill_tps": null,
      "load_s": null,
      "ram_mib": null,
      "vram_mib": 78789.2,
      "settings": "k8v4",
      "note": "Speed sample used effort none, so it is not published."
    },
    {
      "id": "strix-qwen38-flash-next-i4i8",
      "publish": false,
      "label": "Strix Halo Qwen3.8-Flash-Next I4I8, n-gram on disk",
      "family": "qwen38-flash-next",
      "pack_gib": 111.18,
      "context": 131072,
      "tps1": 23.74,
      "tps4": 77.89,
      "tps4_completion_tokens": 909,
      "watts": 105.78,
      "unified_mib": 80294.3,
      "kv": "i8",
      "ngram_placement": "disk",
      "source": "benchmarks/results/strix_halo_qwen38_flash_next_i4i8.json",
      "measured": "2026-12-23",
      "thinking": "off",
      "prefill_tps": null,
      "load_s": null,
      "ram_mib": null,
      "vram_mib": 80294.3,
      "settings": "i8",
      "note": "Speed sample used effort none, so it is not published."
    },
    {
      "id": "strix-nemochonk-nano-2l-bf16",
      "publish": false,
      "label": "Strix Halo NemoChonk Nano IQ1_S + 2L BF16",
      "family": "nemochonk",
      "pack_gib": 46.58,
      "context": 131072,
      "tps1": 11.45,
      "tps4": 31.15,
      "watts": 115.35,
      "unified_mib": 53553.8,
      "kv": "i8",
      "source": "benchmarks/results/strix_halo_nemochonk_2l_bf16.json",
      "measured": "2026-12-23",
      "thinking": "off",
      "prefill_tps": null,
      "load_s": null,
      "ram_mib": null,
      "vram_mib": 53553.8,
      "settings": "i8",
      "note": "Speed sample used effort none, so it is not published."
    },
    {
      "id": "strix-nemochonk-nano-1f3b-bf16",
      "publish": false,
      "label": "Strix Halo NemoChonk Nano IQ1_S + 1F3B BF16",
      "family": "nemochonk",
      "pack_gib": 46.58,
      "context": 131072,
      "tps1": 10.7,
      "tps4": 31.68,
      "watts": 113.45,
      "unified_mib": 53544.2,
      "kv": "i8",
      "source": "benchmarks/results/strix_halo_nemochonk_1f3b_bf16.json",
      "measured": "2026-12-23",
      "thinking": "off",
      "prefill_tps": null,
      "load_s": null,
      "ram_mib": null,
      "vram_mib": 53544.2,
      "settings": "i8",
      "note": "Speed sample used effort none, so it is not published."
    },
    {
      "id": "strix-nemochonk-flash-iq1",
      "publish": false,
      "provisional": true,
      "label": "Strix Halo NemoChonk Flash 422B IQ1_S, disk tier",
      "family": "nemochonk",
      "pack_gib": 109.59,
      "context": 131072,
      "tps1": 0.073,
      "tps4": null,
      "watts": null,
      "unified_mib": 85853.1,
      "card_hold_gib": 77.12,
      "disk_tier_gib": 11.1,
      "kv": "i8",
      "note": "Not the standard 256-token bench. One 64-token decode at effort none, all reasoning, content empty. Speed sample used effort none, so it is not published.",
      "source": "benchmarks/results/strix_halo_nemochonk_flash_iq1.json",
      "measured": "2026-12-23",
      "thinking": "off",
      "prefill_tps": null,
      "load_s": null,
      "ram_mib": null,
      "vram_mib": 85853.1,
      "settings": "i8"
    }
  ],
  "gauntlet": [
    {
      "id": "strix-qwen4-df2",
      "publish": true,
      "model": "Strix Halo Qwen4-35B-A3B MMAScout DF2",
      "provider": "Local (Strix Halo)",
      "passed": 6,
      "total": 8,
      "pct": 75.0,
      "valid": true,
      "completion_tokens": 21083,
      "failed": [
        "q3",
        "q6"
      ],
      "checks": {
        "q1": true,
        "q2": true,
        "q3": false,
        "q4": true,
        "q5": true,
        "q6": false,
        "q7": true,
        "q8": true
      },
      "source": "benchmarks/results/strix_halo_qwen4_df2.json",
      "measured": "2026-12-22",
      "thinking": "on",
      "effort": "high",
      "temperature": null,
      "max_tokens": null,
      "attempts": [
        6
      ]
    },
    {
      "id": "strix-qwen4-w4nl-i8",
      "publish": true,
      "model": "Strix Halo Qwen4-35B-A3B W4NL-I8",
      "provider": "Local (Strix Halo)",
      "passed": 8,
      "total": 8,
      "pct": 100.0,
      "valid": true,
      "completion_tokens": 21469,
      "failed": [],
      "source": "benchmarks/results/strix_halo_qwen4_w4nl_i8.json",
      "measured": "2026-12-23",
      "thinking": "on",
      "effort": "high",
      "temperature": null,
      "max_tokens": 49152,
      "attempts": [
        8
      ],
      "checks": {
        "q1": true,
        "q2": true,
        "q3": true,
        "q4": true,
        "q5": true,
        "q6": true,
        "q7": true,
        "q8": true
      }
    },
    {
      "id": "strix-qwen4-bf16-df2",
      "publish": true,
      "model": "Strix Halo Qwen4-35B-A3B BF16-DF2",
      "provider": "Local (Strix Halo)",
      "passed": 8,
      "total": 8,
      "pct": 100.0,
      "valid": true,
      "completion_tokens": 21951,
      "failed": [],
      "source": "benchmarks/results/strix_halo_qwen4_bf16_df2.json",
      "measured": "2026-12-23",
      "thinking": "on",
      "effort": "high",
      "temperature": null,
      "max_tokens": 49152,
      "attempts": [
        8
      ],
      "checks": {
        "q1": true,
        "q2": true,
        "q3": true,
        "q4": true,
        "q5": true,
        "q6": true,
        "q7": true,
        "q8": true
      }
    },
    {
      "id": "strix-qwen38-flash-next-i4i8",
      "publish": true,
      "model": "Strix Halo Qwen3.8-Flash-Next I4I8",
      "provider": "Local (Strix Halo)",
      "passed": 8,
      "total": 8,
      "pct": 100.0,
      "valid": true,
      "completion_tokens": 49290,
      "failed": [],
      "note": "The 49152-token run was unscored. This score is the 120000-token rerun.",
      "source": "benchmarks/results/strix_halo_qwen38_flash_next_i4i8.json",
      "measured": "2026-12-23",
      "thinking": "on",
      "effort": "high",
      "temperature": null,
      "max_tokens": 120000,
      "attempts": [
        8
      ],
      "checks": {
        "q1": true,
        "q2": true,
        "q3": true,
        "q4": true,
        "q5": true,
        "q6": true,
        "q7": true,
        "q8": true
      }
    },
    {
      "id": "strix-nemochonk-nano-2l-bf16",
      "publish": false,
      "model": "Strix Halo NemoChonk Nano IQ1_S + 2L BF16",
      "provider": "Local (Strix Halo)",
      "passed": null,
      "total": 8,
      "pct": null,
      "valid": false,
      "invalid_reason": "reasoning hit max_tokens before an answer",
      "caps_tried": [
        49152,
        120000
      ],
      "source": "benchmarks/results/strix_halo_nemochonk_2l_bf16_gauntlet.json",
      "measured": "2026-12-23",
      "thinking": "on",
      "effort": "high",
      "temperature": null,
      "max_tokens": null,
      "attempts": [],
      "checks": null
    },
    {
      "id": "strix-nemochonk-nano-1f3b-bf16",
      "publish": false,
      "model": "Strix Halo NemoChonk Nano IQ1_S + 1F3B BF16",
      "provider": "Local (Strix Halo)",
      "passed": null,
      "total": 8,
      "pct": null,
      "valid": false,
      "invalid_reason": "reasoning hit max_tokens before an answer",
      "caps_tried": [
        120000
      ],
      "completion_tokens": 120000,
      "content_chars": 0,
      "source": "benchmarks/results/strix_halo_nemochonk_1f3b_bf16.json",
      "measured": "2026-12-23",
      "thinking": "on",
      "effort": "high",
      "temperature": null,
      "max_tokens": null,
      "attempts": [],
      "checks": null
    }
  ],
  "frontier_gauntlet_already_published": [
    {
      "model": "Claude Opus 5.6 (High)",
      "passed": 8,
      "total": 8
    },
    {
      "model": "Claude Sonnet 5.6 (High)",
      "passed": 8,
      "total": 8
    },
    {
      "model": "DeepSeek V4.1 Flash (High)",
      "passed": 8,
      "total": 8
    },
    {
      "model": "Google Gemini 4 Neon (High)",
      "passed": 8,
      "total": 8
    },
    {
      "model": "OpenAI GPT-6.3 Astra (High)",
      "passed": 7,
      "total": 8
    },
    {
      "model": "xAI Grok 4.7 (High)",
      "passed": 7,
      "total": 8
    },
    {
      "model": "MMAScout Mistral-5-Nano IQ2_XS+2L, RTX 5060 Ti",
      "passed": 3,
      "total": 8
    }
  ],
  "aa": [
    {
      "id": "strix-qwen4-df2-lcb-none",
      "publish": true,
      "effort": "none",
      "suite": "LiveCodeBench v5",
      "passed": 10,
      "n": 30,
      "pct": 33.3,
      "source": "benchmarks/results/strix_halo_qwen4_df2_aa.json"
    },
    {
      "id": "strix-qwen4-df2-aa-xhigh",
      "publish": false,
      "effort": "xhigh",
      "reason": "truncated reasoning; partial scores are not intelligence",
      "source": "benchmarks/results/strix_halo_qwen4_df2_aa_xhigh_truncated.json"
    }
  ],
  "not_yet_measured": [
    "NemoChonk Flash 422B IQ1_S standard 1-slot/4-slot bench and Hard Gauntlet",
    "NemoChonk Flash 422B IQ1_S + MXFP4 2L",
    "NemoChonk Flash 422B IQ1_S + MXFP4 1F3B",
    "Full Terminal-Bench 2.0 run",
    "NemoChonk Flash MXFP4 bookend converts"
  ],
  "tests": []
}
```
