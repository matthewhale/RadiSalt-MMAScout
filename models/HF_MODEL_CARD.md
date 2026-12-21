---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
library_name: radisalt-mmascout
tags:
  - qwen4
  - moe
  - nvfp4
  - mxfp8
  - rad2
  - basalt
  - radiance
  - mmascout
  - radisalt
  - quantized
  - blackwell
  - strix-halo
---

# RadiSalt-MMAScout — Pre-Converted Qwen4-35B-A3B Packs (NVIDIA CUDA & AMD HIP)

> **Engine & Source Code:** [**github.com/matthewhale/RadiSalt-MMAScout**](https://github.com/matthewhale/RadiSalt-MMAScout)  
> **Hosted / Node Ecosystem:** [borrowllm.com](https://borrowllm.com) · [BorrowGPU.com](https://borrowgpu.com) (*FlopSter Studios*)

**RadiSalt-MMAScout** is a unified, dual-backend local MoE inference platform built to run frontier-class Mixture-of-Experts models at **full 262K context** and **high concurrency** on consumer hardware — **without crushing model intelligence into lossy sub-4-bit quants (`IQ3_XXS` / `Q2_0`) just to fit in 16 GB VRAM**.

This Hugging Face repository hosts **all 7 ready-to-run, pre-converted model packs (`619.10 GiB` total)** across both supported GPU ecosystems:

| Pack File | Size | Backend / Format | Target Hardware |
| --- | --- | --- | --- |
| `nvidia/qwen4-35b-a3b-nvfp4-mx8/Qwen4-35B-A3B-NVFP4-MX8-MMAScout.basalt` | **35.19 GiB** | **CUDA `.basalt`** — NVFP4 routed experts + **MXFP8 bookends (`0, 1, 38, 39`)** + NVFP4 KV (`262K`) | NVIDIA Blackwell (`sm_120a`: RTX 5060 Ti 16 GB+), Ampere (`sm_86`), Pascal (`sm_61`) |
| `nvidia/qwen4-35b-a3b-nvfp4/Qwen4-35B-A3B-NVFP4-MMAScout.basalt` | **32.02 GiB** | **CUDA `.basalt`** — NVFP4 routed experts + high-precision attention trunk + NVFP4 KV (`262K`) | NVIDIA Blackwell (`sm_120a`), Ampere (`sm_86`), Pascal (`sm_61`) |
| `nvidia/inkling-2-mini-nvfp4-mx8/Inkling-2-Mini-NVFP4-MX8.basalt` | **18.26 GiB** | **CUDA `.basalt`** — NVFP4 + MXFP8 hybrid pack (`131K` ctx) | NVIDIA Blackwell (`sm_120a`) / Ampere (`sm_86`) |
| `nvidia/inkling-2-mini-unbound-v3.1-nvfp4-q8/Inkling-2-Mini-Unbound-v3.1-NVFP4-q8.basalt` | **18.38 GiB** | **CUDA `.basalt`** — NVFP4 + Q8 hybrid pack (`131K` ctx) | NVIDIA Blackwell (`sm_120a`) / Ampere (`sm_86`) |
| `nvidia/deepseek-v4.1-flash-1214/DeepSeek-V4.1-Flash-1214-MMAScout-01.basalt` + `-02.basalt` | **475.67 GiB** (`268.96` + `206.71`) | **CUDA `.basalt`** (2-part split pack) — 3-tier VRAM → RAM → NVMe DirectIO streaming (`fp8` KV) | NVIDIA Blackwell (`sm_120a`: 16 GB+ VRAM + 64 GB RAM + NVMe) |
| `amd/qwen4-35b-a3b-mmascout-df2/Qwen4-35B-A3B-MMAScout-DF2.rad` | **39.58 GiB** | **HIP `.rad`** (RAD2) — 4-bit `w4nl` (g64, FWHT128) experts + INT8 attention/GDN + FP8 N-gram + 2-bit DFlash2 + `k8v4` KV | AMD Strix Halo (`gfx1151`, Ryzen AI Max+ 395 128 GB unified memory), RDNA3/4 |

---

## Why Test RadiSalt-MMAScout?

Most local runners force an ugly tradeoff on 16 GB GPUs: either crush a 35B MoE model down to `IQ3_XXS` / `Q2_0` (which degrades coding accuracy, causes reasoning-loop drift, and bloats chain-of-thought tokens 2×–3×), or suffer crippling CPU offload stalls.

**RadiSalt-MMAScout** solves this at the engine + pack level:
1. **Keep the Brain in High Precision, Stream the Cold Experts:** Attention trunks, routers, and sensitive bookend layers (`0, 1, 38, 39`) stay in high precision (**MXFP8 / INT8 / BF16**), hot routed experts stay resident in **GPU VRAM (NVFP4)**, and cold experts stream over PCIe from pinned RAM or NVMe DirectIO on demand.
2. **262,144-Token Context in 16 GB VRAM:** Quantized KV cache (`--kv nvfp4` on CUDA, `k8v4` on HIP) delivers ~`17.5k` context tokens per GiB of VRAM so multi-agent swarms and long-horizon reasoning never hit tiny context caps.
3. **Swarm-Ready Shared KV & Hot-Swap:** Built-in **Gen 1–Gen 6 Shared Radix KV Cache** and **PCIe DMA Swarm Hot-Swap** (`26.96 GB/s`, `4.38 ms` to restore 16k tokens = **468× faster than cold prefill**) let dozens of concurrent bots share prefixes and swap sessions cleanly with zero leaked pages.
4. **One Control Plane, Two Native Engines:** A native **C++20 `radisalt` CLI** (`doctor`, `inspect`, `catalog`, `convert`, `serve`, `bench`) unifies both the NVIDIA CUDA engine (`engines/cuda`) and AMD HIP engine (`engines/hip`), paired with a live **Web Telemetry Console** featuring a real-time tessellated memory map (VRAM / RAM / NVMe) and Shared KV dashboard.

---

## Built-In Engine Features

- **3-Tier Memory Hierarchy:** Automatic placement across **GPU VRAM → Pinned System RAM → NVMe DirectIO** (`--resident-experts --ple-io direct`).
- **MXFP8 Bookend Splicing:** Splice BF16/MXFP8 precision onto first/last MoE layers (`0, 1, 38, 39`) directly into `.basalt` packs without re-converting the whole checkpoint.
- **Continuous Multi-Slot Batching:** Run 4, 8, 16, or 32 concurrent agents (`--max-running N`) with shared prefix deduplication.
- **Shared Radix KV & Swarm-KV:** Prefix caching across sessions + RAM-parked conversation KV + DMA hot-swap across swarms.
- **Speculative Decoding:** DFlash2 2-bit draft head (`K=7`) on AMD HIP / Strix Halo (`RAD2`) and native verify-window drafting on CUDA.
- **Drop-In API Dialects:** Serves OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) endpoints plus structured JSON/grammar-constrained decoding.
- **Live Memory, Shared KV & Model Settings Console:** Browser UI showing exact resident VRAM/RAM/NVMe usage on a live **tessellated triangle memory map**, MoE routing heat, slot throughput, Shared KV hit rates, multi-model hot-swap dropdown, and a live **Model Settings modal** (`--max-context`, `--kv`, `--max-running`, VRAM/RAM reserves, Save & Reload).

---

## Verified Performance Benchmarks

### NVIDIA CUDA (`engines/cuda` — Single RTX 5060 Ti 16 GB + 64 GB RAM)

| Benchmark / Workload | Pack | Result | Throughput | Memory Footprint |
| --- | --- | --- | --- | --- |
| **Long-Context Needle-in-a-Haystack (`--kv nvfp4`)** | `NVFP4+MXFP8` (`35.19 GiB`) | **4 / 4 (100%)** at **`43.7K` / `87.3K` / `174.6K` / `243.1K`** actual prompt tokens | **`7,969–8,627 tok/s`** eff. prefill (**`29.58 s` @ `243.1K`!**) | `14.5 GiB` VRAM |
| **Full HumanEval-164 (Pass@1, Greedy)** | `NVFP4+MXFP8` (`35.19 GiB`) | **158 / 164 (`96.34%`)** *(entire 164-problem benchmark)* | **`377.4 tok/s` agg** (`214.7 s` wall across 4 slots) | `14.5 GiB` VRAM |
| **Full AIME 2026 (30 problems, uncapped `131K`, `temp=1`)** | `NVFP4+MXFP8` (`35.19 GiB`) | **28 / 30 (93.33%)** *(fails: problems `#08`, `#15`)* | **`2,481 s`** wall (sequential 1-slot) | `14.5 GiB` VRAM |
| **GSM8K-100** | `NVFP4+MXFP8` (`35.19 GiB`) | **99 / 100 (99.0%)** | **`57.3 s`** wall (4-slot, `temp=0`) | `14.5 GiB` VRAM |
| **GSM8K-50 / Strict IFEval+JSON** | `NVFP4+MXFP8` (`35.19 GiB`) | **49/50 (98.0%)** · **4/4 (100%)** | **`160.1 tok/s`** (1-slot) · **`269.5 tok/s`** (4-slot agg) | `14.5 GiB` VRAM |
| **4-Slot Shared-KV Prefix Cache Hit (`~10K` Charter)** | `NVFP4+MXFP8` (`35.19 GiB`) | **`9,931 / 9,957` (`99.7%`)** cached on **all 4 concurrent slots** | **`1.23 s`** total wall for 4 parallel agents (`39.8K` prompt tok) | `14.5 GiB` VRAM |
| **Uncapped AIME Stress (`aime-1-05` / `aime-1-07`)** | `NVFP4+MXFP8` (`35.19 GiB`) | **`4/4` (100%)** · **`4/4` (100%)** | Up to `12,966` tok deep proof @ `174.7 tok/s` | `14.5 GiB` VRAM |
| **AIME 2026 (Uncapped 128K)** | `NVFP4` (`32.02 GiB`) | **29 / 30 (96.7%)** | `307–355 tok/s` (1-slot) | `14.6 GiB` VRAM |
| **8-Bot Parallel One-Shot Race** | `NVFP4` (`32.02 GiB`) | **100/100** (Tetris 721L / 3D Horse 409L) | **`672.6 tok/s` agg** (`577 t/s` 3D) | `15.0 GiB` VRAM · `23.2 GiB` RAM free |
| **32-Bot Swarm Concurrency** | `NVFP4` (`32.02 GiB`) | **1.53M effective swarm ctx** | **`492.7 tok/s` agg** (`603 t/s` 8-bot warm) | `15.0 GiB` VRAM · `14.1 GiB` RAM free |
| **Gen 6 PCIe DMA Swarm Hot-Swap** | `NVFP4` (`32.02 GiB`) | **50 swarms × 16 bots (800 sessions)** | **`26.96 GB/s` DMA** (`4.38 ms` / 16k = **`468×`** vs cold prefill) | `0` leaked pages (`3.15 ms` GC) |

### AMD HIP (`engines/hip` — Strix Halo `gfx1151`, 128 GB Unified Memory)
- **AIME 2026 (Problems 1–14, `k8v4` KV + DFlash2 `K=7`):** **14 / 14 (100%)**
- **Swarm-KV v0.10.0:** Verified **8 concurrent sequences** at **`262,144` context**

---

## Why NVFP4 / NVFP4+MXFP8 Beats 16 GB-Fit `IQ3_XXS` & Sub-4-Bit Quants

To compare quantization honestly, **all tiny-context / token-cap truncations are excluded** (e.g., `Qwen4 NVFP4` scored `21/43` under an artificial `4,096`-token cap on AIME 2026, then jumped to **`29/30 (96.7%)`** once uncapped to `128K`). Below are **clean-finish** head-to-head results where every model had full room to complete its reasoning:

### Clean-Finish Failure Match-Up (`engine-compare` + Live Uncapped Stress Runs)

| Test | `IQ3_XXS` (16 GB Fit, PolyStrata) | `IQ3_XXS` / `IQ3_S` (Flash Next) | `NVFP4` (Basalt v0.9.0) | **`NVFP4+MXFP8` (`0,1,38,39` MMAScout)** | What Happened |
| --- | --- | --- | --- | --- | --- |
| **`aime-1-05`** (ans `279`) | **FAIL** (`2,048` tok, got `4`) | **FAIL** (`2,048` tok, got `8`/`3`) | **PASS** (`681` tok) | **PASS `4 / 4` (100%)** *(uncapped, avg `4,750` tok, `44.6s`)* | Lower-quant reasoning drift: all three `IQ3` runs spun out and missed; `NVFP4+MXFP8` nailed **4/4** cleanly. |
| **`aime-1-07`** (ans `821`) | **FAIL** (`2,024` tok, got `4`) | capped (`2,048` tok) | — | **PASS `4 / 4` (100%)** *(uncapped, avg `7,550` tok, `63.0s`)* | `IQ3_XXS` finished cleanly under cap and emitted the wrong integer (`4`); `NVFP4+MXFP8` solved **4/4** (even a `12,966`-tok deep proof at `174.7 tok/s`). |
| **`HumanEval/91`** (*is_bored*) | **FAIL** (`285` tok) | **FAIL** (`IQ3_XXS`, `766` tok) | **PASS** (`560` tok) | **PASS `4 / 6`** (`2/2` greedy · `2/4` @ `temp=0.6`) | Both `IQ3_XXS` packs failed cleanly; `NVFP4` & `NVFP4+MXFP8` pass reliably. |
| **`HumanEval/0, 13, 39, 52, 78`** | PASS | **FAIL** (`5/5` on `IQ3_XXS`, `3/5` on `IQ3_S`) | **PASS** (`5/5`) | **PASS** (`9/10`) | Clean-finish coding regressions on sub-4-bit quants vs near-perfect pass on `NVFP4` / `MXFP8`. |
| **Strict `ifeval` + JSON** | — | **0%** (`0/16` `IQ3_XXS`, `0/11` `Q2_0`) | — | **PASS `4 / 4` (100%)** | Lipogram ("no letter e"), exact 3 bullets, exact 8-word uppercase, and grammar-constrained JSON schema all pass. |

### Hidden Tax Even When `IQ3_XXS` Passes: 2×–3.2× Reasoning-Token Bloat
Even on AIME problems where `IQ3_XXS` eventually lands on the right answer, quantization noise causes it to burn **2× to 3.2× more reasoning tokens** than `NVFP4`:
- **`aime-1-04`**: `NVFP4` = `621` tok vs `IQ3_XXS` = `1,228` tok (**2.0×**)
- **`aime-1-06`**: `NVFP4` = `407` tok vs `IQ3_XXS` = `1,287` tok (**3.2×**)
- **`aime-1-08`**: `NVFP4` = `664` tok vs `IQ3_XXS` = `1,542` tok (**2.3×**)

### Why Attention Precision Matters (`OLMoE-1B-7B` Ablation)
- **Stock BF16 ceiling:** `4/8` GSM8K
- **All-FP4 (including Attention):** drops to **`2/8`** GSM8K (50% accuracy loss)
- **INT8 / BF16 Attention + NVFP4 Experts (MMAScout layout):** recovers **`4/8`–`5/8`** GSM8K

---

## Quick Start

Clone and build the engine from **[github.com/matthewhale/RadiSalt-MMAScout](https://github.com/matthewhale/RadiSalt-MMAScout)**:

```powershell
git clone https://github.com/matthewhale/RadiSalt-MMAScout.git
cd RadiSalt-MMAScout
cmake -S . -B build
cmake --build build --config Release

# Check detected NVIDIA CUDA / AMD HIP hardware & engines
.\build\Release\radisalt.exe doctor

# Inspect a downloaded .basalt or .rad pack natively
.\build\Release\radisalt.exe inspect Qwen4-35B-A3B-NVFP4-MX8-MMAScout.basalt

# Serve with 262K NVFP4 KV cache, 4 concurrent slots, and live Web Console
.\build\Release\radisalt.exe serve --pack qwen4-35b-a3b-nvfp4-mx8-cuda --port 8081
```

---

## More Benchmarks & Stats Coming Soon

This model card is actively updated as new sweeps finish. Upcoming additions:
- **Uncapped `Q4_K_M` / `Q4_0` vs `IQ3_XXS` vs `NVFP4+MXFP8` full shootout** (AIME 2025/2026, HumanEval+, GSM8K, IFEval, Long-Context Needle-in-a-Haystack)
- **Full 30/30 AIME 2026 & HumanEval+ runs** on both `Qwen4-35B-A3B-NVFP4-MX8-MMAScout.basalt` and `Qwen4-35B-A3B-MMAScout-DF2.rad`
- **Multi-GPU & Older-Gen Node Sweeps:** Ampere (`RTX 3060 12 GB`) and Pascal (`GTX 1080 Ti 11 GB`) benchmarks for `BorrowGPU.com`
- **475 GiB DeepSeek-V4.1-Flash 3-Tier NVMe DirectIO streaming benchmarks**

---

## License & Attribution
- **Base Model & DFlash2 Draft Weights:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) released under the **[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)**.
- **Engine & MMAScout Extensions:** **[RadiSalt-MMAScout](https://github.com/matthewhale/RadiSalt-MMAScout)** — Copyright © 2026 **FlopSter Studios** (`borrowllm.com` / `BorrowGPU.com`). Built atop MIT-licensed Basalt (`Copyright (c) 2026 Jesús Gulfo`) and Apache-2.0 Radiance (`engines/hip`).
