# Strix Halo testing data

Snapshot: 2026-12-23 06:42 EST (2026-12-23 11:42 UTC)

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

Nano 1F3B BF16 is serving on `http://127.0.0.1:8095`. Throughput is measured. The Hard Gauntlet is still decoding: 111,427 of 120,000 tokens at about 9.51 tok/s, reasoning effort high. No answer has been saved yet. Do not publish a gauntlet score for this run until the result JSON exists and `"valid"` is not false.

Flash IQ1_S and MXFP4 2L / 1F3B bookend GGUFs are split and ready on `R:\RadiSalt-MMAScout\sources\nemochonk-flash-422b-a24b\`. They are not converted or served yet. Full MXFP4 Flash is about 233 GB and does not fit in this machine's GPU memory.

W4NL-I8, BF16-DF2, and Qwen3.8-Flash-Next packs are local and not yet re-benched in this campaign. Mega-context and Terminal-Bench on Strix Halo are not run yet.

## Publish these

### Throughput, memory, watts

| Pack | 1-slot tok/s | 4-slot tok/s | Pack GiB | Memory | RAPL package W | Context | Publish |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| Qwen4-35B-A3B MMAScout DF2 | 184.33 | 443.4 | 39.58 | Unified memory not remeasured. Old sample `gpu_shared_mib` 5094.8 is not a valid unified total. | 119.35 | 131072 | Speed and watts yes. Memory no. |
| NemoChonk Nano IQ1_S + 2L BF16 bookends | 11.45 | 31.15 | 46.58 | 53,553.8 MiB unified (51,120.1 dedicated + 2,433.7 shared) | 115.35 | 131072 | Yes |
| NemoChonk Nano IQ1_S + 1F3B BF16 bookends | 10.7 | 31.68 | 46.58 | Live sample during the gauntlet: 53,760.7 MiB unified (51,316.9 dedicated + 2,443.8 shared). Server held 48.29 GiB on the card at load. Bench JSON not saved yet. | Pending | 131072 | Speed and this memory sample yes, marked provisional until the bench JSON is saved. Watts and gauntlet no. |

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
| Strix Halo NemoChonk Nano 2L BF16 | Strix Halo | unscored | no | 49,152-token run and 120,000-token rerun both hit the cap with empty content. Do not publish 0/8. |
| Strix Halo NemoChonk Nano 1F3B BF16 | Strix Halo | in progress | no | Still decoding. Do not publish a score. |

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
- Flash bookend packs as benchmarked. They are prepared, not served.

## Source files

- `benchmarks/results/strix_halo_qwen4_df2.json`
- `benchmarks/results/strix_halo_qwen4_df2_aa.json`
- `benchmarks/results/strix_halo_qwen4_df2_aa_xhigh_truncated.json`
- `benchmarks/results/strix_halo_qwen4_df2_cap16384.json`
- `benchmarks/results/strix_halo_nemochonk_2l_bf16.json`
- `benchmarks/results/strix_halo_nemochonk_2l_bf16_gauntlet.json`
- `benchmarks/results/frontier_hard_gauntlet.json`
- Live 1F3B bench log, result file not written yet: `benchmarks/results/strix_halo_nemochonk_1f3b_bf16.json`

## Ingest JSON

```json
{
  "schema": "mmascout.strix_halo.testing_data.v1",
  "snapshot_utc": "2026-12-23T11:42:00Z",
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
    "Do not publish the old DF2 gpu_shared_mib sample as unified memory."
  ],
  "live": {
    "model": "nemochonk-1f3b-bf16",
    "endpoint": "http://127.0.0.1:8095/v1",
    "gauntlet_status": "decoding",
    "gauntlet_output_tokens": 111836,
    "gauntlet_max_tokens": 120000,
    "gauntlet_tok_s": 9.5
  },
  "throughput": [
    {
      "id": "strix-qwen4-df2",
      "publish": true,
      "label": "Strix Halo Qwen4-35B-A3B MMAScout DF2",
      "family": "qwen4-35b",
      "pack_gib": 39.58,
      "context": 131072,
      "tps1": 184.33,
      "tps4": 443.4,
      "watts": 119.35,
      "kv": "k8v4",
      "memory_publish": false,
      "memory_note": "Unified memory was not remeasured. gpu_shared_mib 5094.8 is invalid.",
      "source": "benchmarks/results/strix_halo_qwen4_df2.json"
    },
    {
      "id": "strix-nemochonk-nano-2l-bf16",
      "publish": true,
      "label": "Strix Halo NemoChonk Nano IQ1_S + 2L BF16",
      "family": "nemochonk",
      "pack_gib": 46.58,
      "context": 131072,
      "tps1": 11.45,
      "tps4": 31.15,
      "watts": 115.35,
      "unified_mib": 53553.8,
      "kv": "i8",
      "source": "benchmarks/results/strix_halo_nemochonk_2l_bf16.json"
    },
    {
      "id": "strix-nemochonk-nano-1f3b-bf16",
      "publish": true,
      "provisional": true,
      "label": "Strix Halo NemoChonk Nano IQ1_S + 1F3B BF16",
      "family": "nemochonk",
      "pack_gib": 46.58,
      "context": 131072,
      "tps1": 10.7,
      "tps4": 31.68,
      "watts": null,
      "unified_mib": 53760.7,
      "memory_note": "Live sample during the gauntlet, not the finished bench JSON.",
      "card_hold_gib": 48.29,
      "kv": "i8",
      "note": "Throughput printed by the live bench. Result JSON is not saved until the gauntlet finishes.",
      "source": "benchmarks/run_strix_halo_local.py live run nemochonk_1f3b_bf16"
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
      "failed": ["q3", "q6"],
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
      "source": "benchmarks/results/strix_halo_qwen4_df2.json"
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
      "caps_tried": [49152, 120000],
      "source": "benchmarks/results/strix_halo_nemochonk_2l_bf16_gauntlet.json"
    },
    {
      "id": "strix-nemochonk-nano-1f3b-bf16",
      "publish": false,
      "model": "Strix Halo NemoChonk Nano IQ1_S + 1F3B BF16",
      "provider": "Local (Strix Halo)",
      "passed": null,
      "valid": false,
      "status": "in_progress"
    }
  ],
  "frontier_gauntlet_already_published": [
    {"model": "Claude Opus 5.6 (High)", "passed": 8, "total": 8},
    {"model": "Claude Sonnet 5.6 (High)", "passed": 8, "total": 8},
    {"model": "DeepSeek V4.1 Flash (High)", "passed": 8, "total": 8},
    {"model": "Google Gemini 4 Neon (High)", "passed": 8, "total": 8},
    {"model": "OpenAI GPT-6.3 Astra (High)", "passed": 7, "total": 8},
    {"model": "xAI Grok 4.7 (High)", "passed": 7, "total": 8},
    {"model": "MMAScout Mistral-5-Nano IQ2_XS+2L, RTX 5060 Ti", "passed": 3, "total": 8}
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
    "Qwen4-35B-A3B W4NL-I8",
    "Qwen4-35B-A3B BF16-DF2",
    "Qwen3.8-Flash-Next",
    "NemoChonk Flash 422B IQ1_S",
    "NemoChonk Flash 422B IQ1_S + MXFP4 2L",
    "NemoChonk Flash 422B IQ1_S + MXFP4 1F3B",
    "128K/256K mega-context",
    "Terminal-Bench 2.0 Strix Halo slice"
  ]
}
```
