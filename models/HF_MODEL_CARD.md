---
license: apache-2.0
base_model:
  - Qwen/Qwen4-35B-A3B
library_name: radisalt-mmascout
tags:
  - mmascout
  - radisalt
  - moe
  - quantized
  - gguf
  - basalt
  - rad2
  - radiance
  - llama.cpp
  - nvfp4
  - mxfp8
  - mxfp4
  - w4nl
  - iq2_xxs
  - iq1_s
  - bf16
  - qwen4
  - nemochonk
  - mistral5
  - deepseek
  - inkling
  - blackwell
  - ampere
  - pascal
  - strix-halo
  - nvidia
  - amd
---

# RadiSalt-MMAScout — Multi-Model Quantized Packs (`.basalt` · `.rad` · `.gguf`)

> **Engine, Studio & Source Code:** [**github.com/matthewhale/RadiSalt-MMAScout**](https://github.com/matthewhale/RadiSalt-MMAScout)  
> **Hosted / Node Ecosystem:** [borrowllm.com](https://borrowllm.com) · [BorrowGPU.com](https://borrowgpu.com) (*FlopSter Studios*)

> **Warning — use at your own risk:** Running these packs and the RadiSalt-MMAScout software is hard on computing equipment. You should assume it will reduce the longevity of your hardware, similar to cryptocurrency mining. To the maximum extent permitted by law, FlopSter Studios, the authors and contributors are **not liable** for damage to equipment. See the [full disclaimer](https://github.com/matthewhale/RadiSalt-MMAScout/blob/main/DISCLAIMER.md).

> **Note on the Hugging Face sidebar widget (`95B params · nemochonk · 4-bit MXFP4 · 29.7 GB`):**  
> Hugging Face automatically inspects only `.gguf` files for its right-hand model-size / hardware widget, so the sidebar reflects just the GGUF pack (`NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-MXFP4-2L-MMAScout.gguf`). **This repository is a unified multi-model, multi-format hub** hosting **10 ready-to-run packs (11 files, `901.00 GiB` total)** across **5 model families**, **3 container formats (`.basalt`, `.rad`, `.gguf`)**, and **4 GPU architectures (NVIDIA Blackwell, Ampere, Pascal & AMD Strix Halo)**.

---

## Hosted Model Packs (`901.00 GiB` Total)

### 1. NVIDIA CUDA Packs — `.basalt` (`579.52 GiB` · 5 Packs / 6 Files)
Runs on **RadiSalt CUDA (`engines/cuda`)** across **NVIDIA Blackwell (`sm_120a`)**, **Ampere (`sm_86`)**, and **Pascal (`sm_61`)** with 3-tier **VRAM → Pinned RAM → NVMe DirectIO** expert streaming and quantized KV cache.

| Pack File | Size | Model & Quantization | Target Hardware |
| --- | ---: | --- | --- |
| `nvidia/qwen4-35b-a3b-nvfp4-mx8/Qwen4-35B-A3B-NVFP4-MX8-MMAScout.basalt` | **35.19 GiB** | **Qwen4-35B-A3B** — `NVFP4` routed experts + **`MXFP8` 2L bookends (`0, 1, 38, 39`)** + `NVFP4` KV (`262K`–`1.25M` ctx) | NVIDIA Blackwell (`sm_120a`: RTX 5060 Ti 16 GB+), Ampere (`sm_86`), Pascal (`sm_61`) |
| `nvidia/qwen4-35b-a3b-nvfp4/Qwen4-35B-A3B-NVFP4-MMAScout.basalt` | **32.02 GiB** | **Qwen4-35B-A3B** — `NVFP4` routed experts + high-precision attention trunk + `NVFP4` KV (`262K` ctx) | NVIDIA Blackwell (`sm_120a`), Ampere (`sm_86`), Pascal (`sm_61`) |
| `nvidia/inkling-2-mini-nvfp4-mx8/Inkling-2-Mini-NVFP4-MX8.basalt` | **18.26 GiB** | **Inkling-2-Mini** — `NVFP4` + `MXFP8` hybrid pack (`131K` ctx, `int8` KV) | NVIDIA Blackwell (`sm_120a`), Ampere (`sm_86`), Pascal (`sm_61`) |
| `nvidia/inkling-2-mini-unbound-v3.1-nvfp4-q8/Inkling-2-Mini-Unbound-v3.1-NVFP4-q8.basalt` | **18.38 GiB** | **Inkling-2-Mini-Unbound v3.1** — `NVFP4` + `Q8` hybrid pack (`131K` ctx, `int8` KV) | NVIDIA Blackwell (`sm_120a`), Ampere (`sm_86`), Pascal (`sm_61`) |
| `nvidia/deepseek-v4.1-flash-1214/DeepSeek-V4.1-Flash-1214-MMAScout-01.basalt` + `-02.basalt` | **475.67 GiB** (`268.96` + `206.71`) | **DeepSeek-V4.1-Flash-1214** (2-part split pack) — 3-tier VRAM → RAM → NVMe DirectIO streaming (`fp8` KV) | NVIDIA Blackwell (`sm_120a`: 16 GB+ VRAM + 64 GB RAM + NVMe) |

### 2. AMD HIP / Strix Halo Packs — `.rad` / RAD2 (`293.76 GiB` · 4 Packs)
Runs on **RadiSalt HIP (`engines/hip`, Radiance)** targeting **AMD Strix Halo (`gfx1151`, Ryzen AI Max+ 395 128 GB unified memory)**, **RDNA3 / RDNA4**, and **x86 AVX**.

| Pack File | Size | Model & Quantization | Target Hardware |
| --- | ---: | --- | --- |
| `amd/qwen38-flash-next-mmascout/Qwen3.8-Flash-Next-MMAScout.rad` | **111.18 GiB** | **Qwen3.8-Flash-Next (48L MoE)** — RAD2 hybrid quant pack | AMD Strix Halo (`gfx1151`, 128 GB unified memory) |
| `amd/qwen4-35b-a3b-bf16-df2-mmascout/Qwen4-35B-A3B-BF16-DF2-MMAScout.rad` | **104.88 GiB** | **Qwen4-35B-A3B** — Full **`BF16`** weights + 2-bit **DFlash2** speculative draft head (`K=7`) | AMD Strix Halo (`gfx1151`, 128 GB unified memory) |
| `amd/qwen4-35b-a3b-mmascout-df2/Qwen4-35B-A3B-MMAScout-DF2.rad` | **39.58 GiB** | **Qwen4-35B-A3B** — 4-bit `w4nl` (g64, FWHT128) experts + `INT8` attn/GDN + `FP8` N-gram + `BF16` routers + 2-bit **DFlash2** + `k8v4` KV (`262K` ctx) | AMD Strix Halo (`gfx1151`), RDNA3/4, x86 AVX |
| `amd/qwen4-35b-a3b-w4nl-i8-mmascout/Qwen4-35B-A3B-W4NL-I8-MMAScout.rad` | **38.12 GiB** | **Qwen4-35B-A3B** — 4-bit `w4nl` (g64, FWHT128) experts + `INT8` attn/GDN + `FP8` N-gram (standalone non-draft) | AMD Strix Halo (`gfx1151`), RDNA3/4, x86 AVX |

### 3. Cross-Platform Bookend-Spliced GGUF Packs — `.gguf` (`27.70 GiB` / `29.7 GB` · 1 Pack)
Runs on **`llama-server` (`llama.cpp`)** and **MMAScout Studio** (`--moe-cache-fit --kv-unified`) across **NVIDIA Blackwell / Ampere / Pascal (CUDA)**, **AMD Strix Halo / RDNA (ROCm / Vulkan)**, **Apple Silicon (Metal)**, and **CPU**.

| Pack File | Size | Model & Quantization | Target Hardware |
| --- | ---: | --- | --- |
| `gguf/nemochonk-95b-ud-iq2xxs-2l/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-MXFP4-2L-MMAScout.gguf` | **27.70 GiB** (`29.7 GB`) | **NemoChonk-Nano-95B-A7B-Preview (`nemochonk` / Mistral 5 Nano)** — `UD-IQ2_XXS` base + **2L native `MXFP4` bookend MoE layers (`blk.3, 4, 36, 37`)** | NVIDIA Blackwell / Ampere / Pascal (8–24 GB VRAM + 32–64 GB RAM), AMD Strix Halo / RDNA, Metal, CPU |

> **More bookend presets on demand via MMAScout Studio:** Build `UD-IQ1_S + 2L MXFP8/MXFP4`, `IQ2_XXS + 2L MXFP4`, and `IQ2_XS + 2L MXFP4` for **Qwen4-35B-A3B**, **Qwen3.8-Flash-Next (48L)**, and **NemoChonk-Nano-95B** directly via `tools/mmascout_studio.py` or `tools/mmascout_pack.py` (16-stream HTTP Range splicing — downloads only the bookend layers from donor shards).

---

## Hardware & Format Compatibility Matrix

| Hardware / Architecture | Native Format(s) | Supported Quants & Bookends | Engine / Runtime | Notes |
| --- | --- | --- | --- | --- |
| **NVIDIA Blackwell (`sm_120a`)** — RTX 5060 Ti 16 GB, RTX 5070/5080/5090 | `.basalt`, `.gguf` | `NVFP4`, `MXFP8`, `MXFP4`, `Q8`, `UD-IQ1_S` / `UD-IQ2_XXS` / `IQ2_XS` + 2L bookends, `NVFP4` / `FP8` / `INT8` KV | RadiSalt CUDA (`engines/cuda`) & `llama-server` CUDA | Native FP4/FP8 Tensor Cores; 3-tier VRAM → Pinned RAM → NVMe DirectIO; up to `1.25M` ctx in 16 GB VRAM |
| **NVIDIA Ampere (`sm_86`)** — RTX 3060 12 GB, RTX 3080/3090 | `.basalt`, `.gguf` | `NVFP4` (emulated/dequant), `MXFP8`, `MXFP4`, `Q8`, `UD-IQ1_S` / `UD-IQ2_XXS` + 2L bookends | RadiSalt CUDA (`engines/cuda`) & `llama-server` CUDA (`--moe-cache-fit`) | Tested for 12–24 GB consumer & BorrowGPU nodes |
| **NVIDIA Pascal (`sm_61`)** — GTX 1080 Ti 11 GB, P40 24 GB | `.basalt`, `.gguf` | `NVFP4` / `Q8` `.basalt` + `IQ1_S` / `IQ2_XXS` / `MXFP4` `.gguf` | RadiSalt CUDA (`engines/cuda`) & `llama-server` CUDA (`--moe-cache-fit`) | Legacy-GPU MoE offload support for BorrowGPU nodes |
| **AMD Strix Halo (`gfx1151`)** — Ryzen AI Max+ 395 (128 GB unified) | `.rad` (RAD2), `.gguf` | `BF16`, 4-bit `w4nl` (g64 FWHT128) + `INT8` + `FP8` N-gram + 2-bit **DFlash2** (`K=7`), `k8v4` KV; `MXFP4` / `IQ2_XXS` GGUF | RadiSalt HIP (`engines/hip`) & `llama-server` ROCm / Vulkan | Full 128 GB unified memory fits 105–111 GiB packs (BF16 Qwen4, Qwen3.8-Flash-Next) resident with `262K` Swarm-KV |
| **AMD RDNA3/4 & Cross-Platform CPU / Metal** | `.rad`, `.gguf` | `w4nl` + `INT8` `.rad`; `IQ1_S` / `IQ2_XXS` / `IQ2_XS` + 2L `MXFP4` `.gguf` | RadiSalt HIP / `llama-server` | Portable GGUF execution via MMAScout Studio |

---

## Why RadiSalt-MMAScout?

Most local runners force an ugly tradeoff on 8–16 GB GPUs: either crush a large MoE model uniformly into lossy 1–3 bit quants (which degrades coding accuracy, causes reasoning-loop drift, and bloats chain-of-thought tokens 2×–3×), or suffer crippling CPU offload stalls.

**RadiSalt-MMAScout** solves this at both the **engine** and **quantization** level:
1. **Bookend Precision Splicing (2L MXFP8 / MXFP4):** Attention trunks, routers, and the sensitive first/last MoE bookend layers (`0, 1, 38, 39` on Qwen4; `0, 1, 46, 47` on QFN; `blk.3, 4, 36, 37` on NemoChonk) stay in high precision (`MXFP8` / `MXFP4` / `INT8` / `BF16`), while middle routed experts stay compact (`NVFP4`, `w4nl`, `UD-IQ1_S`, or `UD-IQ2_XXS`).
2. **3-Tier Memory Hierarchy:** Automatic placement across **GPU VRAM → Pinned System RAM → NVMe DirectIO** (`--resident-experts --ple-io direct`), letting 35B–475 GiB MoE packs run smoothly on 16 GB GPUs.
3. **Mega-Context in 16 GB VRAM:** Quantized KV cache (`--kv nvfp4` on CUDA, `k8v4` on HIP) delivers `262K` multi-slot context and up to **`1.25M` single-slot needle-in-a-haystack** in 16 GB VRAM.
4. **Swarm-Ready Shared KV & Hot-Swap:** Built-in **Gen 1–Gen 6 Shared Radix KV Cache** and **PCIe DMA Swarm Hot-Swap** (`26.96 GB/s`, `4.38 ms` to restore 16K tokens = **468× faster than cold prefill**).
5. **One Control Plane, Three Formats:** Native C++20 `radisalt` CLI (`doctor`, `inspect`, `catalog`, `convert`, `serve`, `bench`) + **MMAScout Studio** (`tools/mmascout_studio.py`) for 1-click Hugging Face repo importing, bookend splicing, live GPU/RAM telemetry, streaming chat, and 4-slot speed tests.

---

## Verified Performance Benchmarks

### NVIDIA CUDA (`engines/cuda` — Single RTX 5060 Ti 16 GB + 64 GB RAM)

| Benchmark / Workload | Pack | Result | Throughput | Memory Footprint |
| --- | --- | --- | --- | --- |
| **llmQualityGrader (74-prompt full sandbox)** | `Qwen4-35B NVFP4+2L MXFP8` (`35.19 GiB`) | **`98.98%`** (`high`) · **`98.2%`** (`xhigh`) | **`88.8` / `324.7 tok/s`** (`high`) | `14.5 GiB` VRAM |
| **llmQualityGrader (74-prompt full sandbox)** | `QFN-48L UD-IQ1_S+2L MXFP8` (`71.0 GiB`) | **`99.40%`** (`#1` — 100% Core, 100% Code, 6/7 cats 100%) | **`24.6` / `98.1 tok/s`** | `14.5 GiB` VRAM |
| **Long-Context Needle-in-a-Haystack (`--kv nvfp4`)** | `Qwen4-35B NVFP4+2L MXFP8` (`35.19 GiB`) | **6 / 6 (100%)** up to **`1.25M` tokens** (`43.7K`–`243.1K` multi-slot) | **`7,969–8,627 tok/s`** eff. prefill (`29.58 s` @ `243.1K`) | `14.5 GiB` VRAM |
| **Full HumanEval-164 (Pass@1, Greedy)** | `Qwen4-35B NVFP4+2L MXFP8` (`35.19 GiB`) | **158 / 164 (`96.34%`)** | **`377.4 tok/s` agg** (`214.7 s` wall, 4 slots) | `14.5 GiB` VRAM |
| **Full AIME 2026 (30 problems, uncapped)** | `Qwen4-35B NVFP4+2L MXFP8` (`35.19 GiB`) | **28 / 30 (`93.33%`)** (`29/30` on base `NVFP4`) | `307–355 tok/s` (1-slot) | `14.5 GiB` VRAM |
| **GSM8K-100 / Strict IFEval+JSON** | `Qwen4-35B NVFP4+2L MXFP8` (`35.19 GiB`) | **99 / 100 (`99.0%`)** · **4 / 4 (`100%`)** | **`160.1` / `269.5 tok/s`** | `14.5 GiB` VRAM |
| **8-Bot Parallel One-Shot Race / 32-Bot Swarm** | `Qwen4-35B NVFP4` (`32.02 GiB`) | **100/100** · `1.53M` eff. swarm ctx | **`672.6 tok/s`** (8-bot) · **`492.7 tok/s`** (32-bot) | `15.0 GiB` VRAM |
| **Gen 6 PCIe DMA Swarm Hot-Swap** | `Qwen4-35B NVFP4` (`32.02 GiB`) | **50 swarms × 16 bots (800 sessions)** | **`26.96 GB/s` DMA** (`4.38 ms` / 16K = **468×** vs prefill) | `0` leaked pages |
| **NemoChonk-Nano-95B Native MXFP4 (`.basalt`)** | `Mistral-5-Nano-Preview MXFP4` (`55.15 GiB`) | **50/50 (100%)** HumanEval-50 · **49/50 (98%)** GSM8K-50 · **4/4** IFEval | **`29.3` / `100.9 tok/s`** | `13.6 GiB` VRAM |
| **NemoChonk-Nano-95B GGUF (`llama-server` CUDA)** | `IQ1_S + 2L MXFP4` (`24.08 GiB`) | **4/4** IFEval · **33/50 (66%)** HumanEval (`+6%` vs plain `IQ1_S`) | **`54.6` / `151.6 tok/s`** | `14.0 GiB` VRAM |

### AMD HIP (`engines/hip` — Strix Halo `gfx1151`, 128 GB Unified Memory)
- **AIME 2026 (Problems 1–14, `k8v4` KV + DFlash2 `K=7`):** **14 / 14 (100%)**
- **Swarm-KV v0.10.0:** Verified **8 concurrent sequences** at **`262,144` context**

---

## Quick Start

### Option A — MMAScout Studio (1-Click GGUF / Basalt Manager & Chat UI)
```powershell
git clone https://github.com/matthewhale/RadiSalt-MMAScout.git
cd RadiSalt-MMAScout
.\launch-mmascout-studio.ps1
```

### Option B — Native `radisalt` C++20 CLI (`.basalt` & `.rad`)
```powershell
cmake -S . -B build
cmake --build build --config Release

# Check detected NVIDIA CUDA / AMD HIP hardware & engines
.\build\Release\radisalt.exe doctor

# Inspect any .basalt, .rad, or .scout pack natively
.\build\Release\radisalt.exe inspect Qwen4-35B-A3B-NVFP4-MX8-MMAScout.basalt

# Serve with 262K NVFP4 KV cache, 4 concurrent slots, and live Web Console
.\build\Release\radisalt.exe serve --pack qwen4-35b-a3b-nvfp4-mx8-cuda --port 8081
```

### Option C — Serve the NemoChonk-Nano-95B Bookend GGUF (`llama-server`)
```powershell
llama-server -m NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-MXFP4-2L-MMAScout.gguf `
  -ngl 99 -fa on -c 32768 -np 4 --fit on --moe-cache-fit --kv-unified --jinja
```

---

## License & Attribution
- **Base Models:** Qwen4-35B-A3B & Qwen3.8-Flash-Next ([Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)), NemoChonk-Nano-95B-A7B-Preview / Mistral 5 Nano, DeepSeek-V4.1-Flash, and Inkling-2-Mini — subject to each upstream base model's respective license.
- **Engine & MMAScout Extensions:** **[RadiSalt-MMAScout](https://github.com/matthewhale/RadiSalt-MMAScout)** — Copyright © 2026 **FlopSter Studios** (`borrowllm.com` / `BorrowGPU.com`). Built atop MIT-licensed Basalt (`Copyright (c) 2026 Jesús Gulfo`), Apache-2.0 Radiance (`engines/hip`), and `llama.cpp`.
