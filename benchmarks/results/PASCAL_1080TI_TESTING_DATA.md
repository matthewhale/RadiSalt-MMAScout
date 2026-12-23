# GTX 1080 Ti testing data

Snapshot: 2026-12-23 07:07 local (2026-12-23T12:07:51Z)

This file is the ingest dataset for the MMAScout dashboard. Read the JSON block at the bottom. Publish only rows with `"publish": true`. Do not turn a truncated or unfinished run into a score.

**Two engines are in this file.** Only the NVFP4 rows ran on MMAScout-Pascal. Everything else ran on llama.cpp (CUDA backend 2.89.0 from LM Studio). Every row says which in its label and in its `engine` field. `engine_version` is the MMAScout-Pascal commit and does not apply to llama.cpp rows.

## Machine

| Item | Value |
|---|---|
| GPU | GTX 1080 Ti 11 GB (`sm_61`), driver 582.78 |
| CPU / RAM | Ryzen 5 3600X, 32 GB |
| OS | Windows 10 |

## What is finished

Single-stream decode speed, from server timing logs:

| Configuration | tok/s | GPU MiB | Thinking |
|---|---|---|---|
| MMAScout-Pascal · Qwen4-35B-A3B NVFP4, 128K | 18.3 | — | off |
| llama.cpp · Qwen4-35B-A3B 128kRocket, 96K | 64.6 | 10859 | on |
| llama.cpp · Qwen4-35B-A3B 128kRocket, 64K | 61.3 | — | on |
| llama.cpp · Qwen4-35B-A3B UD-IQ1_S, 96K | 61.0 | — | on |
| llama.cpp · Qwen4-35B-A3B UD-IQ1_S + IQ4_XS bookends, 64K | 66.5 | 10931 | on |
| llama.cpp · Ornith-1.0-9B Q8_0, 64K (Q8 KV) | 63.3 | 10485 | on |
| llama.cpp · Ornith-1.0-9B Q8_0, 128K | 62.2 | — | on |
| llama.cpp · Qwen4-35B-A3B UD-IQ1_S + Q8 bookends, 64K | 8.2 | 10891 | on |
| llama.cpp · Qwen4-35B-A3B UD-IQ1_S UltraDense, 64K | 7.6 | 10945 | on |
| llama.cpp · Qwen2.5-Coder-7B (OBLITERATED) Q4_K_M, 32K | 49.8 | — | off |

Hard Gauntlet, one run each (treat small differences as noise):

| Configuration | Score | Thinking |
|---|---|---|
| llama.cpp · Ornith-1.0-9B Q8_0, 64K, think budget 10k | 4/8 | on |
| llama.cpp · Ornith-1.0-9B Q8_0, 128K, think budget 14k, temp 0.6 | 4/8 | on |
| llama.cpp · Ornith-1.0-9B Q8_0, 64K, think budget 3k | 2/8 | on |
| llama.cpp · Qwen4-35B 128kRocket, 64K, think budget 3k | 2/8 | on |
| llama.cpp · Qwen4-35B IQ4 bookends, 64K, think budget 3k | 2/8 | on |
| llama.cpp · Qwen4-35B IQ4 bookends, 64K, think budget 10k | 2/8 | on |
| llama.cpp · Ornith-1.0-9B Q8_0, 128K, think budget 14k, temp 0.2 | 2/8 | on |
| llama.cpp · Ornith-1.0-9B Q8_0, 128K, think budget 14k, temp 0.6, no presence penalty | 2/8 | on |
| llama.cpp · Qwen4-35B UD-IQ1_S, 96K, think budget 3k | 1/8 | on |
| MMAScout-Pascal · Qwen4-35B NVFP4, 128K, temp 0.0 | 1/8 | off |

AA-style 16-task local proxy: MMAScout-Pascal NVFP4 scored 15/16 (thinking off, earlier build).

## What is still running

Nothing. GPU testing is paused after two display driver timeouts on 2026-12-22, one during a Gauntlet run with a CUDA memory fault and one that lost the GPU. The cause is not known.

## Do not publish

- Gauntlet runs that hit the token cap, timed out, or crashed. They are unscored, not 0/8.
- The two 13/16 proxy runs (3 tasks each hit the token cap) and the unfinished llmQualityGrader run.
- The 91.1 and 79.9 tok/s short probes. Speculative decoding on short, predictable text overstates speed.
- Speeds recorded around the driver errors (128K and 196K Qwen4 rows marked `publish: false`).

## Ingest JSON

```json
{
  "schema": 2,
  "snapshot_utc": "2026-12-23T12:07:51Z",
  "hw": "1080ti-11g",
  "hwLabel": "GTX 1080 Ti 11 GB",
  "engine": "MMAScout-Pascal (sm_61) or llama.cpp (see row label)",
  "engine_version": "1a3452a",
  "throughput": [
    {
      "id": "1080ti-mms-nvfp4-128k",
      "publish": true,
      "label": "1080 Ti · MMAScout-Pascal · Qwen4-35B-A3B NVFP4, 128K",
      "family": "qwen4-35b",
      "pack_gib": 32.02,
      "context": 131072,
      "tps1": 18.27,
      "tps4": null,
      "vram_mib": null,
      "watts": null,
      "gsm8k_50": null,
      "humaneval_50": null,
      "thinking": "off",
      "settings": "KV Q4_0; MTP speculative on (91.2% accept); temperature 0.0; max 4096; 1189 tokens; server decode timing",
      "measured": "2026-12-22",
      "source": "gauntlet_pascal_out.log",
      "engine": "MMAScout-Pascal",
      "prefill_tps": null,
      "load_s": null,
      "ram_mib": null
    },
    {
      "id": "1080ti-lcpp-rocket-96k",
      "publish": true,
      "label": "1080 Ti · llama.cpp · Qwen4-35B-A3B 128kRocket, 96K",
      "family": "qwen4-35b",
      "pack_gib": 20.12,
      "context": 98304,
      "tps1": 64.63,
      "tps4": null,
      "vram_mib": 10859,
      "watts": null,
      "gsm8k_50": null,
      "humaneval_50": null,
      "thinking": "on",
      "settings": "KV Q4_0; MTP speculative on; long generation (the 8-problem gauntlet prompt); server decode timing; 12288 tokens (speed only, the answer was cut off)",
      "measured": "2026-12-22",
      "source": "gauntlet_rocket96k_err.log, 375285.txt",
      "engine": "llama.cpp",
      "prefill_tps": null,
      "load_s": null,
      "ram_mib": null
    },
    {
      "id": "1080ti-lcpp-rocket-64k",
      "publish": true,
      "label": "1080 Ti · llama.cpp · Qwen4-35B-A3B 128kRocket, 64K",
      "family": "qwen4-35b",
      "pack_gib": 20.12,
      "context": 65536,
      "tps1": 61.28,
      "tps4": null,
      "vram_mib": null,
      "watts": null,
      "gsm8k_50": null,
      "humaneval_50": null,
      "thinking": "on",
      "settings": "KV Q4_0; MTP speculative on; long generation (the 8-problem gauntlet prompt); server decode timing; temperature 0.6; max 6144",
      "measured": "2026-12-22",
      "source": "sweep_Qwen4-128kRocket_64k.log",
      "engine": "llama.cpp",
      "prefill_tps": null,
      "load_s": null,
      "ram_mib": null
    },
    {
      "id": "1080ti-lcpp-udiq1s-96k",
      "publish": true,
      "label": "1080 Ti · llama.cpp · Qwen4-35B-A3B UD-IQ1_S, 96K",
      "family": "qwen4-35b",
      "pack_gib": 19.81,
      "context": 98304,
      "tps1": 60.95,
      "tps4": null,
      "vram_mib": null,
      "watts": null,
      "gsm8k_50": null,
      "humaneval_50": null,
      "thinking": "on",
      "settings": "KV Q4_0; MTP speculative on; long generation (the 8-problem gauntlet prompt); server decode timing; temperature 0.6; max 6144",
      "measured": "2026-12-22",
      "source": "sweep_Qwen4-UD-IQ1_S_96k.log",
      "engine": "llama.cpp",
      "prefill_tps": null,
      "load_s": null,
      "ram_mib": null
    },
    {
      "id": "1080ti-lcpp-iq4book-64k",
      "publish": true,
      "label": "1080 Ti · llama.cpp · Qwen4-35B-A3B UD-IQ1_S + IQ4_XS bookends, 64K",
      "family": "qwen4-35b",
      "pack_gib": 20.28,
      "context": 65536,
      "tps1": 66.46,
      "tps4": null,
      "vram_mib": 10931,
      "watts": null,
      "gsm8k_50": null,
      "humaneval_50": null,
      "thinking": "on",
      "settings": "KV Q4_0; MTP speculative on; long generation (the 8-problem gauntlet prompt); server decode timing; temperature 0.6; max 6144",
      "measured": "2026-12-22",
      "source": "sweep_Qwen4-IQ4Bookends_64k.log, 375287.txt",
      "engine": "llama.cpp",
      "prefill_tps": null,
      "load_s": null,
      "ram_mib": null
    },
    {
      "id": "1080ti-lcpp-ornith-64k",
      "publish": true,
      "label": "1080 Ti · llama.cpp · Ornith-1.0-9B Q8_0, 64K (Q8 KV)",
      "family": "ornith-9b",
      "pack_gib": 9.11,
      "context": 65536,
      "tps1": 63.3,
      "tps4": null,
      "vram_mib": 10485,
      "watts": null,
      "gsm8k_50": null,
      "humaneval_50": null,
      "thinking": "on",
      "settings": "KV Q8_0; MTP speculative on; long generation (the 8-problem gauntlet prompt); server decode timing; temperature 0.6; max 16384",
      "measured": "2026-12-22",
      "source": "sweep_Ornith-9B-MTP_Q8_64k_high.log, 375287.txt",
      "engine": "llama.cpp",
      "prefill_tps": null,
      "load_s": null,
      "ram_mib": null
    },
    {
      "id": "1080ti-lcpp-ornith-128k",
      "publish": true,
      "label": "1080 Ti · llama.cpp · Ornith-1.0-9B Q8_0, 128K",
      "family": "ornith-9b",
      "pack_gib": 9.11,
      "context": 131072,
      "tps1": 62.25,
      "tps4": null,
      "vram_mib": null,
      "watts": null,
      "gsm8k_50": null,
      "humaneval_50": null,
      "thinking": "on",
      "settings": "KV Q4_0; MTP speculative on; long generation (the 8-problem gauntlet prompt); server decode timing; temperature 0.6; max 16384",
      "measured": "2026-12-22",
      "source": "sweep_ornith_128k_t06.log",
      "engine": "llama.cpp",
      "prefill_tps": null,
      "load_s": null,
      "ram_mib": null
    },
    {
      "id": "1080ti-lcpp-q8book-64k",
      "publish": true,
      "label": "1080 Ti · llama.cpp · Qwen4-35B-A3B UD-IQ1_S + Q8 bookends, 64K",
      "family": "qwen4-35b",
      "pack_gib": 22.32,
      "context": 65536,
      "tps1": 8.17,
      "tps4": null,
      "vram_mib": 10891,
      "watts": null,
      "gsm8k_50": null,
      "humaneval_50": null,
      "thinking": "on",
      "settings": "KV Q4_0; MTP speculative on; 160-token prompt; server decode timing",
      "measured": "2026-12-22",
      "source": "sg2_Qwen4-Q8Bookends_64k_q4.log, 375287.txt",
      "engine": "llama.cpp",
      "prefill_tps": null,
      "load_s": null,
      "ram_mib": null
    },
    {
      "id": "1080ti-lcpp-ultradense-64k",
      "publish": true,
      "label": "1080 Ti · llama.cpp · Qwen4-35B-A3B UD-IQ1_S UltraDense, 64K",
      "family": "qwen4-35b",
      "pack_gib": 20.77,
      "context": 65536,
      "tps1": 7.57,
      "tps4": null,
      "vram_mib": 10945,
      "watts": null,
      "gsm8k_50": null,
      "humaneval_50": null,
      "thinking": "on",
      "settings": "KV Q4_0; MTP speculative on; 160-token prompt; server decode timing",
      "measured": "2026-12-22",
      "source": "sg2_Qwen4-UltraDense_64k_q4.log, 375287.txt",
      "engine": "llama.cpp",
      "prefill_tps": null,
      "load_s": null,
      "ram_mib": null
    },
    {
      "id": "1080ti-lcpp-coder7b-32k",
      "publish": true,
      "label": "1080 Ti · llama.cpp · Qwen2.5-Coder-7B (OBLITERATED) Q4_K_M, 32K",
      "family": "qwen2.5-coder",
      "pack_gib": 4.36,
      "context": 32768,
      "tps1": 49.81,
      "tps4": null,
      "vram_mib": null,
      "watts": null,
      "gsm8k_50": null,
      "humaneval_50": null,
      "thinking": "off",
      "settings": "KV Q8_0; no speculative decoding; 160-token prompt; server decode timing",
      "measured": "2026-12-22",
      "source": "rdpsafe_Qwen2.5-Coder-7B_64k_q8.log",
      "engine": "llama.cpp",
      "prefill_tps": null,
      "load_s": null,
      "ram_mib": null
    },
    {
      "id": "1080ti-lcpp-udiq1s-128k-probe",
      "publish": false,
      "label": "1080 Ti · llama.cpp · Qwen4-35B-A3B UD-IQ1_S, 128K",
      "family": "qwen4-35b",
      "pack_gib": 19.81,
      "context": 131072,
      "tps1": 91.09,
      "tps4": null,
      "vram_mib": 10878,
      "watts": null,
      "gsm8k_50": null,
      "humaneval_50": null,
      "thinking": "on",
      "settings": "KV Q4_0; MTP speculative on; 160-token prompt; server decode timing. Not representative: very predictable prompt, 96% draft acceptance",
      "measured": "2026-12-22",
      "source": "sg2_Qwen4-UD-IQ1_S_128k_q4.log, 375287.txt",
      "engine": "llama.cpp",
      "prefill_tps": null,
      "load_s": null,
      "ram_mib": null
    },
    {
      "id": "1080ti-lcpp-rocket-64k-q8kv-probe",
      "publish": false,
      "label": "1080 Ti · llama.cpp · Qwen4-35B-A3B 128kRocket, 64K (Q8 KV)",
      "family": "qwen4-35b",
      "pack_gib": 20.12,
      "context": 65536,
      "tps1": 79.86,
      "tps4": null,
      "vram_mib": null,
      "watts": null,
      "gsm8k_50": null,
      "humaneval_50": null,
      "thinking": "on",
      "settings": "KV Q8_0; MTP speculative on; 128-token probe. Not representative of long generation",
      "measured": "2026-12-22",
      "source": "probe_64k_q8_fa_on.log",
      "engine": "llama.cpp",
      "prefill_tps": null,
      "load_s": null,
      "ram_mib": null
    },
    {
      "id": "1080ti-lcpp-rocket-128k-q4",
      "publish": false,
      "label": "1080 Ti · llama.cpp · Qwen4-35B-A3B 128kRocket, 128K",
      "family": "qwen4-35b",
      "pack_gib": 20.12,
      "context": 131072,
      "tps1": 7.37,
      "tps4": null,
      "vram_mib": null,
      "watts": null,
      "gsm8k_50": null,
      "humaneval_50": null,
      "thinking": "on",
      "settings": "KV Q4_0; MTP speculative on. Held back: a GPU driver error was logged during this period",
      "measured": "2026-12-22",
      "source": "gauntlet_rocket_err.log",
      "engine": "llama.cpp",
      "prefill_tps": null,
      "load_s": null,
      "ram_mib": null
    },
    {
      "id": "1080ti-lcpp-rocket-128k-q8kv",
      "publish": false,
      "label": "1080 Ti · llama.cpp · Qwen4-35B-A3B 128kRocket, 128K (Q8 KV)",
      "family": "qwen4-35b",
      "pack_gib": 20.12,
      "context": 131072,
      "tps1": 9.98,
      "tps4": null,
      "vram_mib": null,
      "watts": null,
      "gsm8k_50": null,
      "humaneval_50": null,
      "thinking": "on",
      "settings": "KV Q8_0; MTP speculative on; 128-token probe. Held back: GPU driver error just before",
      "measured": "2026-12-22",
      "source": "probe_128k_q8_fa_on.log",
      "engine": "llama.cpp",
      "prefill_tps": null,
      "load_s": null,
      "ram_mib": null
    },
    {
      "id": "1080ti-lcpp-udiq1s-196k",
      "publish": false,
      "label": "1080 Ti · llama.cpp · Qwen4-35B-A3B UD-IQ1_S, 196K",
      "family": "qwen4-35b",
      "pack_gib": 19.81,
      "context": 200704,
      "tps1": 10.62,
      "tps4": null,
      "vram_mib": 11010,
      "watts": null,
      "gsm8k_50": null,
      "humaneval_50": null,
      "thinking": "on",
      "settings": "KV Q4_0; MTP speculative on; 160-token prompt; server decode timing. Held back: GPU driver errors minutes earlier; needs a re-run",
      "measured": "2026-12-22",
      "source": "sg_Qwen4-UD-IQ1_S_196k_q4.log, 375285.txt",
      "engine": "llama.cpp",
      "prefill_tps": null,
      "load_s": null,
      "ram_mib": null
    }
  ],
  "gauntlet": [
    {
      "id": "g-ornith-64k-low",
      "publish": true,
      "valid": true,
      "model": "1080 Ti · llama.cpp · Ornith-1.0-9B Q8_0, 64K, think budget 3k",
      "provider": "Local (Pascal)",
      "passed": 2,
      "total": 8,
      "checks": {
        "q1": true,
        "q2": true,
        "q3": false,
        "q4": false,
        "q5": false,
        "q6": false,
        "q7": false,
        "q8": false
      },
      "thinking": "on",
      "completion_tokens": 3996,
      "source": "gauntlet_sweep_results.json",
      "measured": null,
      "attempts": [],
      "effort": null,
      "temperature": null,
      "max_tokens": null
    },
    {
      "id": "g-rocket-64k-low",
      "publish": true,
      "valid": true,
      "model": "1080 Ti · llama.cpp · Qwen4-35B 128kRocket, 64K, think budget 3k",
      "provider": "Local (Pascal)",
      "passed": 2,
      "total": 8,
      "checks": {
        "q1": true,
        "q2": true,
        "q3": false,
        "q4": false,
        "q5": false,
        "q6": false,
        "q7": false,
        "q8": false
      },
      "thinking": "on",
      "completion_tokens": 4422,
      "source": "gauntlet_sweep_results.json",
      "measured": null,
      "attempts": [],
      "effort": null,
      "temperature": null,
      "max_tokens": null
    },
    {
      "id": "g-udiq1s-96k-low",
      "publish": true,
      "valid": true,
      "model": "1080 Ti · llama.cpp · Qwen4-35B UD-IQ1_S, 96K, think budget 3k",
      "provider": "Local (Pascal)",
      "passed": 1,
      "total": 8,
      "checks": {
        "q1": false,
        "q2": true,
        "q3": false,
        "q4": false,
        "q5": false,
        "q6": false,
        "q7": false,
        "q8": false
      },
      "thinking": "on",
      "completion_tokens": 4187,
      "source": "gauntlet_sweep_results.json",
      "measured": null,
      "attempts": [],
      "effort": null,
      "temperature": null,
      "max_tokens": null
    },
    {
      "id": "g-iq4book-64k-low",
      "publish": true,
      "valid": true,
      "model": "1080 Ti · llama.cpp · Qwen4-35B IQ4 bookends, 64K, think budget 3k",
      "provider": "Local (Pascal)",
      "passed": 2,
      "total": 8,
      "checks": {
        "q1": true,
        "q2": true,
        "q3": false,
        "q4": false,
        "q5": false,
        "q6": false,
        "q7": false,
        "q8": false
      },
      "thinking": "on",
      "completion_tokens": 4349,
      "source": "gauntlet_sweep_results.json",
      "measured": null,
      "attempts": [],
      "effort": null,
      "temperature": null,
      "max_tokens": null
    },
    {
      "id": "g-iq4book-64k-high",
      "publish": true,
      "valid": true,
      "model": "1080 Ti · llama.cpp · Qwen4-35B IQ4 bookends, 64K, think budget 10k",
      "provider": "Local (Pascal)",
      "passed": 2,
      "total": 8,
      "checks": {
        "q1": true,
        "q2": true,
        "q3": false,
        "q4": false,
        "q5": false,
        "q6": false,
        "q7": false,
        "q8": false
      },
      "thinking": "on",
      "completion_tokens": 11606,
      "source": "gauntlet_high_results.json",
      "measured": null,
      "attempts": [],
      "effort": null,
      "temperature": null,
      "max_tokens": null
    },
    {
      "id": "g-ornith-64k-high",
      "publish": true,
      "valid": true,
      "model": "1080 Ti · llama.cpp · Ornith-1.0-9B Q8_0, 64K, think budget 10k",
      "provider": "Local (Pascal)",
      "passed": 4,
      "total": 8,
      "checks": {
        "q1": true,
        "q2": true,
        "q3": false,
        "q4": true,
        "q5": true,
        "q6": false,
        "q7": false,
        "q8": false
      },
      "thinking": "on",
      "completion_tokens": 10905,
      "source": "gauntlet_high_results.json",
      "measured": null,
      "attempts": [],
      "effort": null,
      "temperature": null,
      "max_tokens": null
    },
    {
      "id": "g-ornith-128k-t02",
      "publish": true,
      "valid": true,
      "model": "1080 Ti · llama.cpp · Ornith-1.0-9B Q8_0, 128K, think budget 14k, temp 0.2",
      "provider": "Local (Pascal)",
      "passed": 2,
      "total": 8,
      "checks": {
        "q1": true,
        "q2": false,
        "q3": false,
        "q4": false,
        "q5": true,
        "q6": false,
        "q7": false,
        "q8": false
      },
      "thinking": "on",
      "completion_tokens": 14994,
      "source": "gauntlet_ornith_128k_opt.json",
      "measured": null,
      "attempts": [],
      "effort": null,
      "temperature": null,
      "max_tokens": null
    },
    {
      "id": "g-ornith-128k-t06",
      "publish": true,
      "valid": true,
      "model": "1080 Ti · llama.cpp · Ornith-1.0-9B Q8_0, 128K, think budget 14k, temp 0.6",
      "provider": "Local (Pascal)",
      "passed": 4,
      "total": 8,
      "checks": {
        "q1": true,
        "q2": true,
        "q3": false,
        "q4": false,
        "q5": true,
        "q6": false,
        "q7": true,
        "q8": false
      },
      "thinking": "on",
      "completion_tokens": 15202,
      "source": "gauntlet_ornith_128k_t06.json",
      "measured": null,
      "attempts": [],
      "effort": null,
      "temperature": null,
      "max_tokens": null
    },
    {
      "id": "g-ornith-128k-t06-pp0",
      "publish": true,
      "valid": true,
      "model": "1080 Ti · llama.cpp · Ornith-1.0-9B Q8_0, 128K, think budget 14k, temp 0.6, no presence penalty",
      "provider": "Local (Pascal)",
      "passed": 2,
      "total": 8,
      "checks": {
        "q1": true,
        "q2": false,
        "q3": false,
        "q4": false,
        "q5": true,
        "q6": false,
        "q7": false,
        "q8": false
      },
      "thinking": "on",
      "completion_tokens": 14992,
      "source": "gauntlet_ornith_128k_pp0.json",
      "measured": null,
      "attempts": [],
      "effort": null,
      "temperature": null,
      "max_tokens": null
    },
    {
      "id": "g-mms-nvfp4-128k",
      "publish": true,
      "valid": true,
      "model": "1080 Ti · MMAScout-Pascal · Qwen4-35B NVFP4, 128K, temp 0.0",
      "provider": "Local (Pascal)",
      "passed": 1,
      "total": 8,
      "checks": {
        "q1": false,
        "q2": false,
        "q3": false,
        "q4": false,
        "q5": false,
        "q6": true,
        "q7": false,
        "q8": false
      },
      "thinking": "off",
      "completion_tokens": 1189,
      "source": "gauntlet_1080ti_nvfp4.json",
      "measured": null,
      "attempts": [],
      "effort": null,
      "temperature": null,
      "max_tokens": null
    },
    {
      "id": "g-rocket-96k-cutoff",
      "publish": false,
      "valid": false,
      "model": "1080 Ti · llama.cpp · Qwen4-35B 128kRocket, 96K (hit 12288-token cap, no answer)",
      "provider": "Local (Pascal)",
      "passed": null,
      "total": 8,
      "checks": {},
      "thinking": "on",
      "completion_tokens": 12288,
      "source": "gauntlet_1080ti_rocket96k.json",
      "measured": null,
      "attempts": [],
      "effort": null,
      "temperature": null,
      "max_tokens": null
    },
    {
      "id": "g-rocket-96k-timeout",
      "publish": false,
      "valid": false,
      "model": "1080 Ti · llama.cpp · Qwen4-35B 128kRocket, 96K (request timed out)",
      "provider": "Local (Pascal)",
      "passed": null,
      "total": 8,
      "checks": {},
      "thinking": "on",
      "completion_tokens": null,
      "source": "hg_128kRocket_96k_low.log",
      "measured": null,
      "attempts": [],
      "effort": null,
      "temperature": null,
      "max_tokens": null
    },
    {
      "id": "g-ornith-64k-nofile",
      "publish": false,
      "valid": false,
      "model": "1080 Ti · llama.cpp · Ornith-1.0-9B, 64K (run did not finish grading)",
      "provider": "Local (Pascal)",
      "passed": null,
      "total": 8,
      "checks": {},
      "thinking": "on",
      "completion_tokens": null,
      "source": "hg_Ornith9B_Q8_64k_low.log",
      "measured": null,
      "attempts": [],
      "effort": null,
      "temperature": null,
      "max_tokens": null
    },
    {
      "id": "g-ornith-64k-t02-crash",
      "publish": false,
      "valid": false,
      "model": "1080 Ti · llama.cpp · Ornith-1.0-9B, 64K, temp 0.2 (GPU driver crash)",
      "provider": "Local (Pascal)",
      "passed": null,
      "total": 8,
      "checks": {},
      "thinking": "on",
      "completion_tokens": null,
      "source": "sweep_Ornith-9B_64k_q8_t02_14k.log",
      "measured": null,
      "attempts": [],
      "effort": null,
      "temperature": null,
      "max_tokens": null
    },
    {
      "id": "g-ornith-96k-crash",
      "publish": false,
      "valid": false,
      "model": "1080 Ti · llama.cpp · Ornith-1.0-9B, 96K (GPU lost mid-run)",
      "provider": "Local (Pascal)",
      "passed": null,
      "total": 8,
      "checks": {},
      "thinking": "on",
      "completion_tokens": null,
      "source": "sweep_ornith_96k_pp05.log",
      "measured": null,
      "attempts": [],
      "effort": null,
      "temperature": null,
      "max_tokens": null
    }
  ],
  "other_results": [
    {
      "publish": true,
      "suite": "16-task local proxy of AA v5.0.2 categories (not Artificial Analysis test sets)",
      "label": "1080 Ti · MMAScout-Pascal · Qwen4-35B-A3B NVFP4",
      "passed": 15,
      "n": 16,
      "thinking": "off",
      "settings": "temperature 0.0; max 2048 per task; every task finished normally; run on an earlier build, before MTP was added",
      "source": "aa_v5_pascal_nvfp4.json"
    },
    {
      "publish": false,
      "suite": "16-task local proxy of AA v5.0.2 categories (not Artificial Analysis test sets)",
      "label": "1080 Ti · llama.cpp · Qwen4-35B-A3B 128kRocket",
      "passed": null,
      "n": 16,
      "thinking": "on",
      "settings": "temperature 0.0; max 2048. Unscored: 13 tasks passed, the other 3 hit the token cap",
      "source": "eval_128krocket.json"
    },
    {
      "publish": false,
      "suite": "16-task local proxy of AA v5.0.2 categories (not Artificial Analysis test sets)",
      "label": "1080 Ti · llama.cpp · Qwen4-35B-A3B IQ4 bookends",
      "passed": null,
      "n": 16,
      "thinking": "on",
      "settings": "temperature 0.0; max 2048. Unscored: 13 tasks passed, the other 3 hit the token cap",
      "source": "aa_v5_iq1s_iq4bookends.json"
    },
    {
      "publish": false,
      "suite": "llmQualityGrader",
      "label": "1080 Ti · llama.cpp · Qwen4-35B-A3B IQ1_S 2-layer Q8 bookends",
      "passed": null,
      "n": 92,
      "thinking": "on",
      "settings": "effort high; 4 concurrent. Unfinished: stopped after 48 of 92 prompts, never graded",
      "source": "470860.txt"
    }
  ],
  "not_yet_measured": [
    "GSM8K-50",
    "HumanEval-50",
    "power draw",
    "4-slot throughput",
    "nvidia-smi GPU memory for MMAScout-Pascal",
    "MMAScout-Pascal Hard Gauntlet with thinking on",
    "benchmarks/run_pascal_1080ti.py (official one-command run)"
  ],
  "tests": []
}
```
