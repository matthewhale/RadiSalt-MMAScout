# RadiSalt-MMAScout v0.1.0

**Unified High-Speed Multi-Vendor MoE Inference Suite (NVIDIA CUDA + AMD HIP / Strix Halo)**

`RadiSalt-MMAScout` unifies two verified, maximum-speed C++20 inference engines—**NVIDIA CUDA** (`engines/cuda`) and **AMD HIP / Strix Halo** (`engines/hip`)—behind a single native **C++20** control-plane binary (`radisalt`), a unified web console (featuring a 3-tier VRAM/RAM/NVMe memory map and live **Shared KV** telemetry), a shared model catalog ([`FlopSterStudios/RadiSalt-MMAScout`](https://huggingface.co/FlopSterStudios/RadiSalt-MMAScout) on Hugging Face), and unified conversion & benchmark tooling.

Its core mission is simple: **run higher-precision, higher-intelligence frontier MoE models on accessible hardware, and share one unified KV cache across 16+ concurrent coding agent sessions.**

> **Support the Benchmarks & Hardware Lab:** Want to see MMAScout tested on more GPUs (Ampere, Ada, Blackwell, Pascal, Strix Halo, multi-GPU)? [**Help Me Buy Hardware (PayPal)**](https://paypal.me/flopster) · [**Live Benchmark Dashboard**](https://matthewhale.github.io/RadiSalt-MMAScout/)

> [!WARNING]
> **Use at your own risk.** This software is hard on computing equipment. You should assume it will reduce the longevity of your hardware, similar to cryptocurrency mining. To the maximum extent permitted by law, FlopSter Studios, the authors and contributors are **not liable** for damage to equipment from using this software. See [`DISCLAIMER.md`](DISCLAIMER.md).

### Quick Install (Windows 11 — Zero Git Required)

Two separate native Windows `.exe` launchers are published on [**GitHub Releases**](https://github.com/matthewhale/RadiSalt-MMAScout/releases/latest) (no Git required):

1. **[`MMAScout-Studio.exe`](https://github.com/matthewhale/RadiSalt-MMAScout/releases/latest/download/MMAScout-Studio.exe) *(Works on ANY GPU — GTX 1080, RTX 2080 Ti, RTX 3080 Ti, RTX 50-series, CPU)*:**
   Double-click to launch the **Unified MMAScout Studio Web UI** (`http://127.0.0.1:8088/studio`) — browse & download published presets, inspect any `.gguf` / `.basalt` model, and splice low-quant bases + high-quant bookends (auto-fetches embeddable Python if missing, zero Git needed).
2. **[`RadiSalt-MMAScout-Engine-Setup.exe`](https://github.com/matthewhale/RadiSalt-MMAScout/releases/latest/download/RadiSalt-MMAScout-Engine-Setup.exe) *(Blackwell RTX 50-Series / CUDA 13 Serving Engine)*:**
   Double-click to install the full **RadiSalt-MMAScout** CUDA serving engine (`basalt.exe`), download published `.basalt` models from [`FlopSterStudios/RadiSalt-MMAScout`](https://huggingface.co/FlopSterStudios/RadiSalt-MMAScout) over 16 parallel streams, and auto-open the web console on `http://127.0.0.1:8081` (includes `MMAScout Studio` built in at `/studio`).
3. **PowerShell 1-Liners (PS 5.1 & PS 7):**
   ```powershell
   # MMAScout Studio (any GPU — GGUF & Basalt bookend splicer + model hub):
   irm https://raw.githubusercontent.com/matthewhale/RadiSalt-MMAScout/main/launch-mmascout-studio.ps1 | iex

   # Full RadiSalt Engine Installer (Blackwell RTX 50-series):
   irm https://raw.githubusercontent.com/matthewhale/RadiSalt-MMAScout/main/install-radisalt.ps1 | iex
   ```

> **Code Signing:** Free code signing provided by [SignPath.io](https://about.signpath.io/), certificate by [SignPath Foundation](https://signpath.org/). See [`PRIVACY.md`](PRIVACY.md) for our privacy and code signing policy.

- **AMD Strix Halo (`gfx1151`, 128 GB Unified Memory)** — *Radiance 2.10.1 + MMAScout-Strix-Halo v0.7.0–v0.10.0*:
  - Hybrid high-precision `.rad` (RAD2) packs (`w4nl` routed experts + INT8 attention/GDN/shared + BF16 routers/HC + `k8v4` KV + DFlash2 K=7)
  - **Swarm-KV Unified Shared KV Cache**: byte-identical charter reuse, additive checkpoint matching, session garbage collection, and prefix save/reload—maximizing unified-memory utilization across **16+ concurrent agent sessions** at `262,144` context
  - Verified **14 / 14** on AIME 2026 problems 1–14 on `Qwen4-35B-A3B` hybrid RAD2 (`39.58 GiB`)
- **NVIDIA Hardware (`RadiSalt` CUDA — Blackwell `sm_120a` serving; Ampere `sm_86` & Pascal `sm_61` standalone kernel benches)** — *Basalt v0.9 + MMAScout Gen 1–6*:
  - Full `.basalt` OpenAI/Anthropic serving (`basalt.exe`) targets **Blackwell (`sm_120`, RTX 50-series) + CUDA 13**, bringing higher-quant, higher-intelligence frontier MoE models to **16 GB VRAM hardware** (such as a single RTX 5060 Ti 16 GB) at practical-to-blazing speeds
  - Standalone `sm_86` (RTX 3060 12 GB) and `sm_61` (GTX 1080 Ti 11 GB, CUDA 12.x) CUDA kernel + Gen 6 Shared-KV benchmarks live under `packages/ampere-3060/` and `packages/pascal-1080ti/` *(note: these are standalone kernel benches, not a `.basalt` HTTP serving engine)*
  - 3-tier **VRAM → Pinned Host RAM → DirectIO NVMe** `ScoutExpertStore` + NVFP4/MXFP8 bookend splicing + `--kv nvfp4` (`262,144` context in `14.6 GiB` VRAM)
  - **Gen 6 `SharedKvRadixCache` + Multi-Swarm PCIe DMA Hot-Swap** (`26.96 GB/s`, `468x` faster than cold prefill, `0` leaked pages)
  - Verified **29 / 30 (96.7%) AIME 2026** on `Qwen4-35B-A3B` NVFP4 (`32.02 GiB`) on a single **RTX 5060 Ti 16 GB** (`307–355 tok/s` single-stream, `672.6 tok/s` 8-bot race, `492.7 tok/s` 32-bot swarm)

---

## Upstream Project Contributions & Lineage

`RadiSalt-MMAScout` stands on the shoulders of an extraordinary open-source inference ecosystem. Every upstream project, kernel lineage, and license notice is preserved in [`NOTICE`](NOTICE), [`engines/cuda/THIRD_PARTY_LICENSES`](engines/cuda/THIRD_PARTY_LICENSES), and [`engines/hip/NOTICE`](engines/hip/NOTICE).

### NVIDIA CUDA Engine (`engines/cuda`) Lineage

| Project | License | Role in `RadiSalt-MMAScout` |
|---|---|---|
| **[Basalt](https://github.com/jesdga95/basalt)** *(v0.9, Jesús Gulfo & contributors)* | MIT | Core Blackwell (`sm_120`/`sm_121`) MoE inference engine, `.basalt` container format, OpenAI/Anthropic API server, and web console foundation. |
| **[Strata](https://github.com/Niko1221/Strata)** *(Niko1221 & contributors)* | MIT | Original codebase from which Basalt was derived. |
| **[Infernix](https://github.com/Wallawalla47/Infernix)** *(Ian Ranson & contributors)* | Apache-2.0 | Adapted TMA NVFP4/FP8 GEMMs, grouped NVFP4 expert GEMM, INT8 prompt attention, chunked Gated Delta Net (GDN), and PDL decode-window kernels. |
| **[NInfer](https://github.com/Neroued/ninfer)** *(Neroued & contributors)* | Apache-2.0 | Adapted FP8/INT8 W8A8 TMA GEMMs, QSA block-union sparse attention, pipelined NVFP4 TMA experts, DFlash2 head top-k, and speculative MTP cost model/controller. |
| **[ggml & llama.cpp](https://github.com/ggml-org/llama.cpp)** *(Georgi Gerganov & the ggml authors)* | MIT | CPU/MMQ kernels, GBNF grammar engine, JSON-schema-to-grammar builder, Qwen3.5 pre-tokenizer & Unicode tables, and `gguf-py`. |
| **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** *(Turboderp)* & **[sushi](https://github.com/beamivalice/sushi)** *(Theinruj Toranavikrai, David Dalcu)* | MIT | EXL3 and STQ-Trellis (`PAIR1`) mixed-bitrate quantization formats and tile layouts. |
| **[ingine-batch](https://github.com/satellitedown/ingine-batch)** *(satellitedown)* | Apache-2.0 | Batched MXFP8/NVFP4 grouped expert MMA tile design. |
| **[Project Maya](https://github.com/mw00/project-maya)** *(Peasant Smith & contributors)* | MIT | DeepSeek-V4.1 cache roundings and packed rows. |

### AMD HIP / CPU Engine (`engines/hip`) Lineage

| Project | License | Role in `RadiSalt-MMAScout` |
|---|---|---|
| **[Radiance](https://codeberg.org/StillDeadcode/radiance)** *(v2.10.1, Deadcode & the radiance contributors)* | Apache-2.0 | Core C++20/HIP multi-modal inference server, `.rad` (RAD2) containers, plugin ABI (`libhalo`, `libr4d`, `libr3d`, `libr2d`, `libv20`, `libcdna`, `libavx`), IQR/W4/EXL3 quantizers, DFlash2/MTP/DSpark speculation, and OpenAI/Anthropic/vLLM/llama-server APIs. |
| **[Hanover Research Windows 11 & Strix Halo Port](https://www.hanoverresearch.com/)** *(2026)* | Apache-2.0 | Native Win32 pure-HIP backend, recorded-pass HIP Graph tape replay, Windows WDDM unified-memory carve-out discovery (`79.56 GiB` claimable VRAM on 128 GiB Strix Halo), native Win32 512-byte Direct Overlapped IOCP-128 NVMe n-gram (PLE) reader, and MSVC/TheRock CMake support. |
| **[r9700-exact-serving](https://github.com/mikoskinen/r9700-exact-serving)** *(Mikael Koskinen)* & **radiance-exl3** *(Dylan Johnston)* | Apache-2.0 | DeepSeek-V4.1-Flash multi-row decode GEMMs, full-vocabulary DSpark walk, weight sidecar, and EXL3 routed-expert kernels. |
| **[llama.cpp](https://github.com/ggml-org/llama.cpp)**, **[yyjson](https://github.com/ibireme/yyjson)**, **[cpp-httplib](https://github.com/yhirose/cpp-httplib)** | MIT | Tokenizers, GBNF samplers, GGML quant blocks, JSON parser, and HTTP server primitives. |

> **Model & Ecosystem Credits:** Upstream checkpoints, drafters, and chat dialects from **Qwen**, **DeepSeek**, **Tencent** (Hy4-flash / Hy-Memory), **Thinking Machines Lab** (Inkling 2 Mini), **Baidu** (ERNIE-5.5-Flash), **Google** (Gemma 3/4), **Mistral AI** (Mistral 5 Nano), **Unsloth**, **NVIDIA** (NVFP4 / Nemotron), **QUASAR-QAT**, and **z-lab / RadixArk** (DFlash 2). See [`engines/hip/NOTICE`](engines/hip/NOTICE) for the full Radiance community contributor roll.

---

## MMAScout Enhancements: Higher Quants on Lower Hardware

Traditional local inference forces a painful tradeoff: either drop to heavily degraded 2-bit/3-bit quants to fit in 16 GB VRAM, or suffer single-digit tok/s CPU offload. **MMAScout** eliminates that tradeoff on both NVIDIA and AMD hardware by placing high-precision weights where intelligence lives and streaming cold MoE experts across a 3-tier memory hierarchy.

### 1. RadiSalt on NVIDIA Hardware (16 GB VRAM & Legacy GPUs)

RadiSalt brings MMAScout Gen 1–6 to NVIDIA GPUs so `32–475 GiB` frontier MoE models run on **16 GB VRAM cards** (and down to 11–12 GB legacy GPUs) at practical, high-throughput speeds:

- **3-Tier `ScoutExpertStore` (VRAM → Pinned Host RAM → DirectIO NVMe)**:
  - **Tier 1 (GPU VRAM):** Dense attention trunk, shared experts, routers, frequency-pinned hot experts, and active KV cache.
  - **Tier 2 (CUDA Page-Locked Host RAM):** Warm routed experts and parked multi-swarm KV pages, bounded by `--ram-reserve-mib` (e.g. `10240 MiB`) so the host OS never starves.
  - **Tier 3 (4096-byte DirectIO NVMe):** Cold routed experts fetched in parallel batches via `DirectFile::submit_batch` (`--ple-io direct`).
- **Higher-Precision Selective Quantization & Bookend Splicing**:
  - Routed experts in **NVFP4 (`E2M1 g16`)** paired with a high-precision attention trunk and optional **MXFP8 bookend layer splicing** (`--experts-mxfp8 0,1,38,39` from BF16) to preserve reasoning accuracy without blowing up VRAM.
  - **NVFP4 KV Cache (`--kv nvfp4`)** packs up to `262,144` context tokens into `14.6 GiB` VRAM on a single 16 GB GPU.
- **Multi-Generation NVIDIA Kernel Coverage**:
  - **Blackwell (`sm_120a`, RTX 5060 Ti 16 GB+ — Full `.basalt` Serving Engine):** Native 2:4 sparse MMA (`sparse24_mma.cuh`) + NVFP4 TMA pipelines + OpenAI/Anthropic HTTP server (`basalt.exe`, requires CUDA 13).
  - **Ampere (`sm_86`, RTX 3060 12 GB — Standalone Kernel & Shared-KV Bench):** 3-tier VRAM/RAM/NVMe execution benchmark (`packages/ampere-3060/build_and_test_3060.ps1`, not a `.basalt` HTTP server).
  - **Pascal (`sm_61`, GTX 1080 Ti 11 GB — Standalone Kernel & Shared-KV Bench, CUDA 12.x):** Tensor-Core-free NVFP4 GEMV (shared-memory E2M1 LUT + branchless IEEE E4M3 decode) & `__dp4a` INT8 GEMV benchmark (`packages/pascal-1080ti/build_and_test_1080ti.ps1`, not a `.basalt` HTTP server).

#### Verified NVIDIA 16 GB Benchmarks (`RTX 5060 Ti 16 GB` + `64 GB RAM`)

| Model Pack | Pack Size | Hardware | Verified Result | Throughput |
|---|---|---|---|---|
| `Qwen4-35B-A3B` NVFP4 (`--kv nvfp4`, 262k ctx) | `32.02 GiB` | Single RTX 5060 Ti 16 GB | **29 / 30 (96.7%) AIME 2026** (`14.6 GiB` VRAM) | **307–355 tok/s** (single-stream) |
| `Qwen4-35B-A3B` NVFP4+MXFP8 (`0,1,38,39`) — **Mega-Context Needle (`1M` native → `1.25M` YaRN, `--kv nvfp4`)** | `35.19 GiB` | Single RTX 5060 Ti 16 GB | **6 / 6 (100%)** at **`256K` / `512K` / `900K` / `980K` / `1.10M` / `1.25M`** actual prompt tokens | **`5,724 tok/s` pp · `137.5 tok/s` tg @ `980K`** (`4,460` pp · `61.1` tg @ `1.25M`) |
| `Qwen4-35B-A3B` NVFP4+MXFP8 (`0,1,38,39`) — **Long-Context Needle (`--kv nvfp4`)** | `35.19 GiB` | Single RTX 5060 Ti 16 GB | **4 / 4 (100%)** at **`43.7K` / `87.3K` / `174.6K` / `243.1K`** actual prompt tokens | **7,969–8,627 tok/s** eff. prefill (**`29.58 s` @ `243.1K`!**) |
| `Qwen4-35B-A3B` NVFP4+MXFP8 (`0,1,38,39`) — **Full HumanEval-164 (Pass@1)** | `35.19 GiB` | Single RTX 5060 Ti 16 GB | **158 / 164 (`96.34%`)** *(entire benchmark, `temp=0`)* | **377.4 tok/s** aggregate (`214.7 s` total) |
| `Qwen4-35B-A3B` NVFP4+MXFP8 (`0,1,38,39`) — **Full AIME 2026 (30, uncapped 131K, `temp=1`)** | `35.19 GiB` | Single RTX 5060 Ti 16 GB | **28 / 30 (93.33%)** *(fails: `#08`, `#15`)* | **~41 min** wall sequential (`2,481 s`) |
| `Qwen4-35B-A3B` NVFP4+MXFP8 (`0,1,38,39`) — **GSM8K-100** | `35.19 GiB` | Single RTX 5060 Ti 16 GB | **99 / 100 (99.0%)** *(fail: `gsm-012`)* | **57.3 s** wall (4-slot, `temp=0`) |
| `Qwen4-35B-A3B` NVFP4+MXFP8 (`0,1,38,39`) — **GSM8K-50 / Strict IFEval+JSON** | `35.19 GiB` | Single RTX 5060 Ti 16 GB | **49/50 (98.0%)** · **4/4 (100%)** | **160.1 tok/s** (1-slot) · **269.5 tok/s** (4-slot agg) |
| `Qwen4-35B-A3B` NVFP4+MXFP8 (`0,1,38,39`) — **4-Slot Shared-KV Charter Hit** | `35.19 GiB` | Single RTX 5060 Ti 16 GB | **`9,931 / 9,957` (`99.7%`)** cached on **all 4 parallel slots** | **`1.23 s`** total wall for 4 concurrent ~10K-tok agents |
| `Qwen4-35B-A3B` NVFP4+MXFP8 (`0,1,38,39`) — **Uncapped AIME Stress (`aime-1-05`, `aime-1-07`)** | `35.19 GiB` | Single RTX 5060 Ti 16 GB | **`4/4` (100%)** on `aime-1-05` · **`4/4` (100%)** on `aime-1-07` | Up to `12,966` tok deep proof @ `174.7 tok/s` |
| `Qwen4-35B-A3B` NVFP4 — 8-Bot One-Shot Race | `32.02 GiB` | Single RTX 5060 Ti 16 GB | **100 / 100** | **672.6 tok/s** aggregate |
| `Qwen4-35B-A3B` NVFP4 — 32-Bot Swarm Sweep | `32.02 GiB` | Single RTX 5060 Ti 16 GB | **1.53M** effective swarm context | **492.7 tok/s** aggregate |
| Gen 6 Multi-Swarm PCIe DMA Hot-Swap (16k ctx) | `32.02 GiB` | Single RTX 5060 Ti 16 GB | `4.38 ms` restore (**468x** vs cold prefill, `0` leaked pages) | **26.96 GB/s** DMA |
| `DeepSeek-V4.1-Flash-1214` (2-part split pack) | `475.67 GiB` | Single RTX 5060 Ti 16 GB + RAM + NVMe | Stage 4 verified 3-tier streaming | Interactive 16 GB execution |

#### Verified Single-Slot Mega-Context Needle-in-a-Haystack (`256K → 1.25M` on Single 16 GB RTX 5060 Ti)

Reproducible via [`benchmarks/run_megactx_test.py`](benchmarks/run_megactx_test.py) (`Qwen4-35B-A3B-NVFP4-MX8-MMAScout.basalt`, `--max-running 1 --kv nvfp4`, `temp=0.0`, needle at 50% depth; raw JSON in [`qwen4_1m_single_slot.json`](benchmarks/results/qwen4_1m_single_slot.json) and [`qwen4_2m_single_slot.json`](benchmarks/results/qwen4_2m_single_slot.json)):

| Context Depth | RoPE | Exact Prompt Tokens | Needle Recall | Wall Time | Prompt Prefill (`pp`) | Decode (`tg`) | Peak VRAM |
|---|---|---:|---|---:|---:|---:|---:|
| **`256K`** | Native (`1M`) | `256,067` | **PASS** | `31.24 s` | `8,436.7 tok/s` | `104.0 tok/s` | `14,946 MiB` (`14.60 GiB`) |
| **`512K`** | Native (`1M`) | `512,071` | **PASS** | `71.55 s` | `7,326.0 tok/s` | `72.6 tok/s` | `14,944 MiB` (`14.59 GiB`) |
| **`900K`** | Native (`1M`) | `900,067` | **PASS** | `150.30 s` | `6,018.1 tok/s` | `113.7 tok/s` | `14,922 MiB` (`14.57 GiB`) |
| **`980K` (~1M)** | Native (`1M`) | `980,092` | **PASS** | `171.69 s` | `5,723.8 tok/s` | `137.5 tok/s` | `14,979 MiB` (`14.63 GiB`) |
| **`1.10M`** | YaRN `2×` (`2M`) | `1,100,072` | **PASS** | `211.64 s` | `5,328.0 tok/s` | `28.1 tok/s` | `15,025 MiB` (`14.67 GiB`) |
| **`1.25M`** | YaRN `2×` (`2M`) | **`1,250,068`** | **PASS** | **`281.31 s`** | **`4,459.7 tok/s`** | **`61.1 tok/s`** | **`15,021 MiB` (`14.67 GiB`)** |
| **`1.50M`** | YaRN `2×` (`2M`) | `1,500,080` | Elastic KV cap | — | — | — | Clean reject (`+1,716 MiB` over floor; physical ceiling `~1.35M–1.40M`) |

#### Why NVFP4 / NVFP4+MXFP8 Beats 16 GB-Fit `IQ3_XXS` & Sub-4-Bit Quants *(Truncations Excluded)*

All comparisons below exclude tiny-context / token-cap truncations (only **clean-finish** outcomes are counted). Full raw JSON logs live in [`benchmarks/results/`](benchmarks/results/):

| Test | `IQ3_XXS` (16 GB Fit) | `IQ3_XXS` / `IQ3_S` (Flash Next) | `NVFP4` (Basalt v0.9) | **`NVFP4+MXFP8` (MMAScout)** | Finding |
|---|---|---|---|---|---|
| **`aime-1-05`** (`279`) | **FAIL** (`2,048` tok, got `4`) | **FAIL** (`2,048` tok, got `8`/`3`) | **PASS** (`681` tok) | **PASS `4 / 4` (100%)** | All three `IQ3` runs drifted and missed; `NVFP4+MXFP8` solved 4/4 cleanly. |
| **`aime-1-07`** (`821`) | **FAIL** (`2,024` tok, got `4`) | capped (`2,048` tok) | — | **PASS `4 / 4` (100%)** | `IQ3_XXS` finished cleanly under cap with wrong answer; `NVFP4+MXFP8` passed 4/4. |
| **`HumanEval/91`** | **FAIL** (`285` tok) | **FAIL** (`IQ3_XXS`, `766` tok) | **PASS** (`560` tok) | **PASS `4 / 6`** (`2/2` greedy) | Clean-finish logic failure on both `IQ3_XXS` packs. |
| **Strict `ifeval` + JSON** | — | **0%** (`0/16` `IQ3_XXS`, `0/11` `Q2_0`) | — | **PASS `4 / 4` (100%)** | Lipogram ("no letter e"), exact bullet count, word-count uppercase, & JSON schema all pass. |
| **AIME Token Bloat** | **2.0×–3.2×** longer CoT | **2.0×–3.0×** longer CoT | **1.0×** baseline | Compact & exact | Even when `IQ3_XXS` passes (`aime-1-04/06/08`), quant noise burns 2–3.2× more tokens. |

- **RadiSalt Web Console (`engines/cuda/serve/web/`):** Includes a live **tessellated triangle VRAM / System RAM / NVMe memory map** showing resident experts and routing heat, a unified **Shared KV** tab, a multi-model router dropdown (`models/radisalt-serve.json`), and a live **Model Settings modal** (`GET/POST /api/model/settings`) for editing context length, KV precision, concurrency slots, and VRAM/RAM reserves right from the browser.

### 2. MMAScout on AMD Strix Halo (`gfx1151`, 128 GB Unified Memory)

`MMAScout-Strix-Halo` (v0.7.0–v0.10.0) unlocks Strix Halo's unified memory and `libhalo` WMMA cores for high-intelligence hybrid packs and massive multi-session concurrency:

- **Precision-Tiered `.rad` (RAD2) Hybrid Packs** (`Qwen4-35B-A3B`, `39.58 GiB`):
  - **4-bit `w4nl` (g64, FWHT128)** routed MoE experts (`15.47 GiB`, 20,480 tensors)
  - **INT8 (g128, FWHT128)** dense attention, GDN/SSM, and shared experts (`1.59 GiB`) + INT8 output head (`492.58 MiB`)
  - **FP8 E4M3** N-gram table (`19.07 GiB`) + **BF16** embeddings, routers, and hyper-connections (`2.75 GiB`)
  - **2-bit DFlash2** speculative draft head (`132.62 MiB`) with SWA-2048 BF16 drafter KV (`--scout-k 7`)
- **Memory & Concurrency Optimizations:** Win32 DirectIO, **`k8v4` compressed KV cache**, `--vram-cap` memory budgeting, unique-expert telemetry, and **Swarm-KV v0.10.0** shared prefix caching across `262,144` context.
- **Verified Quality:** **14 / 14** on AIME 2026 problems 1–14 (`k8v4` KV + DFlash2 K=7).

---

## Submitting Test Results

Every test machine records the same fields and runs the same standard tests. See
[`benchmarks/TESTING_GUIDE.md`](benchmarks/TESTING_GUIDE.md); results appear on the
[public page](https://matthewhale.github.io/RadiSalt-MMAScout/).

## Architecture & Generational Gains

![RadiSalt-MMAScout Unified Platform Architecture](docs/assets/radisalt-mmascout-platform-architecture.png)

![CUDA MMAScout Architecture](docs/assets/cuda-mmascout-architecture.png)

![CUDA MMAScout Generational Gains](docs/assets/cuda-mmascout-generational-gains.png)

![HIP Strix Halo Architecture](docs/assets/hip-strix-halo-architecture.png)

![HIP Strix Halo Generation Changes](docs/assets/hip-strix-halo-generation-changes.png)

---

## Unified Shared KV Cache for Multi-Agent Swarms (16+ Concurrent Sessions)

When running 16+ coding agents in parallel against the same repository, standard inference servers duplicate the system prompt, tool definitions, and codebase context **16+ separate times**—exhausting VRAM/unified memory and burning minutes on redundant prefill.

**RadiSalt-MMAScout** solves this internally on **both** engines with a unified, content-addressed Shared KV Cache:

| Capability | AMD Strix Halo (`engines/hip` — Swarm-KV v0.10.0) | NVIDIA CUDA (`engines/cuda` — Gen 6 `SharedKvRadixCache`) |
|---|---|---|
| **Sharing Mechanism** | Deepest-checkpoint prefix matching (`prefix-resume: nearest`) | Content-addressed 64-token radix page table (`SharedKvRadixCache`) |
| **KV Compression** | `k8v4` (`kv-cache-dtype: k8v4`) | `nvfp4` (`--kv nvfp4`, ~`450 KB` per 64-token page) |
| **Cross-Agent Append** | Append shared facts to charter → later agents resume at next 2048-tok checkpoint | `extend_lease()` immediately exposes newly appended pages to all parallel slots |
| **Offload / Persistence** | `prefix-cache-save` to disk + `POST /admin/prefix-cache/save` | Tier 1 VRAM Hot ↔ Tier 2 Pinned RAM Warm over PCIe DMA (`26.96 GB/s`) |
| **Garbage Collection** | `DELETE /sessions?label=<swarm>/<bot>&keep_tokens=<N>` + `prefix-cache-ttl` | Refcounted `release_swarm()` + TTL/LRU `gc_sweep()` (`0` leaked pages) |
| **Hit Telemetry** | `timings.cache_n > 0` in response JSON | `reused` tokens + live **Shared KV** tab in RadiSalt web console |

### Server Configuration for 16+ Concurrent Agent Sessions

#### AMD Strix Halo (`radiance.yaml`)

> **Important Strix Halo Rule:** On Strix Halo, the DFlash2 drafter window is `2,048` tokens and linear-state checkpoints are spaced every `2,048` tokens (a prefix hit stops `2,048` tokens before prompt end so the drafter window can recompute). To guarantee shared-prefix hits across 16+ agents, keep your **byte-identical shared charter > 8,192 tokens** and place per-agent instructions after it. See [`engines/hip/docs/SWARM-KV.md`](engines/hip/docs/SWARM-KV.md) for full details.

```yaml
server:
  host: 127.0.0.1
  port: 8080

models:
  mmascout-qwen4-swarm:
    model: D:/LocalLLM/models/qwen4-35b-a3b/qwen4-35b-a3b-mmascout-df2.rad
    prefix-resume: nearest
    prefix-cache-mib: 16384        # 16 GiB shared prefix pool (raise to 24576+ on 128 GB Strix Halo)
    prefix-cache-ttl: 0            # Keep finished swarm charter resident until explicitly released
    prefix-cache-save: C:/Projects/RadiSalt-MMAScout/cache/swarm-prefix.kv
    max-num-seqs: 16               # Scale to 16–32 concurrent sessions with k8v4 + shared charter
    max-model-len: 262144
    kv-cache-dtype: k8v4
```

#### NVIDIA 16 GB Hardware (`radisalt` / CUDA Server)

```powershell
# Launch 16-slot (or 32-slot) shared-KV server on a single 16 GB RTX 5060 Ti + 64 GB RAM
python -m serve.server `
  --engine-bin .\engines\cuda\bin\basalt.exe `
  --model E:\Models\basalt\Qwen4-35B-A3B-NVFP4-MMAScout.basalt `
  --host 127.0.0.1 --port 8080 --gpu 0 `
  --alias mmascout-qwen4-swarm `
  --max-context 262144 --max-running 16 --kv nvfp4 --fit-max-tokens `
  --checkpoint-pool-mib 16384 `
  --resident-experts --ple-io direct --vision off `
  --vram-reserve-mib 1024 --ram-reserve-mib 10240
```

---

## Coding Engine Templates (`OpenCode`, `Hermes`, `Pi`)

To maximize KV cache reuse and run **16+ parallel coding sessions** without thrashing memory, every coding engine must structure its prompts identically so the server matches the shared prefix on every turn.

### The 3 Golden Rules for 90–99% Shared KV Hit Rates

1. **Block 1 — Byte-Identical Shared Charter (First):** Place the immutable system prompt, repository map, architecture docs, coding conventions, and **deterministically ordered tool schemas** at the very start. **Never** put timestamps, UUIDs, random nonces, git SHA diffs, agent names, or working-directory variations inside Block 1. *(On Strix Halo, ensure Block 1 is `> 8,192` tokens so it crosses multiple 2,048-token checkpoints.)*
2. **Block 2 — Append-Only Shared Blackboard (Optional):** When an agent discovers a shared fact (e.g., an API contract, schema, or build fix), append it strictly to the **end** of Block 1 so every subsequent agent resumes from the new deeper checkpoint with zero recompute of Block 1.
3. **Block 3 — Per-Agent Task Delta (Strictly Last):** Put the agent's name, role, assigned files/issues, and turn-by-turn tool outputs **after** the charter. Tag each request with `session_id: "<swarm-id>/<agent-name>"` so Swarm GC can release finished agent tails while keeping Block 1 pinned.

### Shared Charter File (`CHARTER.md` / `AGENTS.md` Template)

Keep one canonical file in your repo root (e.g. `.radisalt/CHARTER.md`) that all 16+ agent sessions load verbatim as their prefix:

```markdown
<!-- RADISALT SHARED SWARM CHARTER — DO NOT INSERT TIMESTAMPS OR AGENT IDs -->
# Repository Charter & Architecture Contract
- Project: <repo-name>
- Build & Test Commands: <exact commands>
- Coding Standards & Constraints: <conventions>
- Core File Map & Module Boundaries:
  <paste stable directory tree, key interfaces, and type definitions here>
  <on Strix Halo, include enough stable repo context to exceed 8,192 tokens>

# Shared Blackboard (Append-Only)
<!-- Orchestrator appends verified cross-agent discoveries below this line -->
```

---

### 1. OpenCode Template (`opencode.json`)

Configure [OpenCode](https://opencode.ai/) to target your local RadiSalt-MMAScout server as an OpenAI-compatible provider, with a shared instruction file so all parallel OpenCode sessions hit the same KV prefix:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "radisalt": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "RadiSalt-MMAScout Local",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "local-radisalt"
      },
      "models": {
        "mmascout-qwen4-swarm": {
          "name": "Qwen4-35B-A3B MMAScout (Shared KV)",
          "limit": {
            "context": 262144,
            "output": 16384
          }
        }
      }
    }
  },
  "model": "radisalt/mmascout-qwen4-swarm",
  "instructions": [
    ".radisalt/CHARTER.md"
  ]
}
```

**Maximizing 16+ parallel OpenCode sessions:**
- Keep `instructions` pointing to the exact same `.radisalt/CHARTER.md` across all worktrees/panes and disable dynamic date/time injection in custom system prompts.
- Launch one warm-up session first so Block 1 populates VRAM/unified memory, then fan out 16+ parallel `opencode run "<task>"` workers—each worker immediately hits the cached charter prefix and only allocates KV pages for its own task delta.

---

### 2. Hermes Template (Provider Config + Swarm Orchestrator)

Configure Hermes to point at RadiSalt-MMAScout's OpenAI-compatible endpoint (`http://127.0.0.1:8080/v1`) and pass `session_id` per worker so Strix Halo Swarm-KV and CUDA `SharedKvRadixCache` can track and garbage-collect each agent cleanly:

```yaml
# hermes-radisalt.yaml
model:
  provider: openai-compatible
  base_url: http://127.0.0.1:8080/v1
  api_key: local-radisalt
  model: mmascout-qwen4-swarm
  temperature: 0.0
  max_tokens: 8192

swarm:
  max_concurrency: 16
  shared_charter_file: .radisalt/CHARTER.md
  session_id_template: "{swarm_id}/{agent_name}"
  # Keep the shared charter warm while releasing finished worker tails (Strix Halo):
  on_agent_complete:
    method: DELETE
    url: "http://127.0.0.1:8080/sessions?label={swarm_id}/{agent_name}&keep_tokens=8192"
  # Optional: persist charter to disk before server restart:
  on_swarm_checkpoint:
    method: POST
    url: "http://127.0.0.1:8080/admin/prefix-cache/save"
```

**Hermes / Swarm Orchestrator System Prompt Template:**

```text
You are coordinating a coding swarm of 16+ agents against one local RadiSalt-MMAScout server.
1. Load .radisalt/CHARTER.md byte-for-byte as the first prefix of every agent request.
2. Never edit, summarize, reorder tools, or insert timestamps/IDs inside the charter.
3. Assign each worker session_id "<swarm-id>/<agent-name>" and place its specific task strictly after the charter.
4. When a worker produces a verified fact all agents need, append it to the Shared Blackboard at the end of the charter so later workers resume from the deeper KV checkpoint.
5. Verify cache hits: on Strix Halo check timings.cache_n > 0; on NVIDIA CUDA check reused tokens / Shared KV tab.
6. When a worker finishes, release its tail with DELETE /sessions?label=<swarm-id>/<agent-name>&keep_tokens=<charter_tokens> so the shared charter stays hot in memory.
```

---

### 3. Pi Coding Agent Template (`~/.pi/agent/models.json` + Swarm Launcher)

Configure [Pi](https://github.com/badlogic/pi-mono) with a custom OpenAI-compatible provider in `~/.pi/agent/models.json`:

```json
{
  "providers": {
    "radisalt": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "apiKey": "local-radisalt",
      "api": "openai-completions",
      "models": [
        {
          "id": "mmascout-qwen4-swarm",
          "name": "Qwen4-35B-A3B MMAScout (Shared KV)",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 262144,
          "maxTokens": 16384
        }
      ]
    }
  }
}
```

**Launching 16+ parallel Pi agents on one shared KV charter:**

```powershell
# 1. Warm the shared charter once (populates VRAM / unified-memory KV pages)
pi --provider radisalt --model mmascout-qwen4-swarm `
   --system-prompt (Get-Content -Raw .radisalt/CHARTER.md) `
   -p "Acknowledge the charter and reply READY."

# 2. Fan out 16+ parallel workers sharing the exact same byte-identical charter prefix
1..16 | ForEach-Object -Parallel {
  $charter = Get-Content -Raw .radisalt/CHARTER.md
  pi --provider radisalt --model mmascout-qwen4-swarm `
     --system-prompt $charter `
     -p "Agent #$_: review module-$_ against the charter and output a unified diff."
} -ThrottleLimit 16
```

### Swarm-KV Lifecycle & Verification Endpoints

| Operation | Endpoint / Check | Purpose |
|---|---|---|
| **Verify Cache Hit** | HIP: `timings.cache_n > 0` · CUDA: `reused` / **Shared KV** tab | Confirms the agent reused cached charter pages instead of cold-prefilling. |
| **List Active Sessions** | `GET /sessions` | Inspect active swarm session labels on Strix Halo. |
| **Release Agent Tail (Keep Charter)** | `DELETE /sessions?label=<swarm>/<agent>&keep_tokens=8192` | Frees per-agent tail KV while keeping the shared charter pinned in memory. |
| **Release Agent Completely** | `DELETE /sessions?label=<swarm>/<agent>&keep_tokens=0` | Drops all KV held exclusively by that session. |
| **Persist Prefix Cache** | `POST /admin/prefix-cache/save` | Saves the hot prefix cache to disk for instant reload on next startup. |
| **Reset All Cached Prefixes** | `POST /reset_prefix_cache` | Clears all cached prefixes across swarms. |

---

## Quick Start (`radisalt` C++20 CLI & Web Console)

Build the native C++20 `radisalt` binary with CMake:

```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Run `radisalt`:

```powershell
# Probe NVIDIA (sm_120a/86/61) and AMD (gfx1151) GPUs, RAM, and engine binaries
.\build\Release\radisalt.exe doctor

# List all cataloged .basalt, .rad (RAD2), and .scout packs (add --verify-local to check disk)
.\build\Release\radisalt.exe catalog --verify-local

# Zero-copy native C++20 binary header inspection (.basalt BASALTMF, .rad RAD1/v2, .scout)
.\build\Release\radisalt.exe inspect E:\Models\basalt\Qwen4-35B-A3B-NVFP4-MMAScout.basalt

# Unified converter dispatcher (preview with --dry-run)
.\build\Release\radisalt.exe convert --pack qwen4-35b-a3b-nvfp4-cuda --model <HF_BF16_DIR> --out <OUT.basalt> --dry-run
.\build\Release\radisalt.exe convert --pack qwen4-35b-a3b-mmascout-df2-hip --model <HF_BF16_DIR> --draft-model <DF2_DIR> --out <OUT.rad> --dry-run

# Unified server launcher (auto-detects CUDA for .basalt, HIP for .rad)
.\build\Release\radisalt.exe serve --model <MODEL.basalt|MODEL.rad> --port 8080 --dry-run

# Launch the unified web Control Panel (3-tier VRAM/RAM/NVMe map + Shared KV tab)
.\build\Release\radisalt.exe ui --port 8787
```

---

## Repository Layout

| Path | Contents | License |
|---|---|---|
| `CMakeLists.txt`, `include/radisalt/`, `src/`, `tests/` | Native C++20 `radisalt` CLI, binary container inspector, catalog, converter & server dispatcher | **MIT** |
| `ui/` | Unified web Control Panel (hardware detection, catalog, HF downloader, 1-click presets & launcher) | **MIT** |
| `models/catalog.json`, `models/CATALOG.md` | Unified catalog of verified `.basalt`, `.rad` (RAD2), and `.scout` packs & recipes | **MIT** |
| `benchmarks/` | Curated CUDA/Swarm benchmark suites (`oneshot_harness`, concurrency sweep, multi-swarm hot-swap) | **MIT** |
| `packages/` | Standalone node bring-up scripts for Ampere (`RTX 3060 12 GB`) and Pascal (`GTX 1080 Ti 11 GB`) | **MIT** |
| `engines/cuda/` | Basalt v0.9 + MMAScout Gen 1–6 CUDA engine (`sm_120a`, `sm_86`, `sm_61`) & unified Shared KV console | **MIT** (`engines/cuda/LICENSE`) |
| `engines/hip/` | Radiance 2.10.1 + Hanover Research Win11 port + MMAScout-Strix-Halo v0.10.0 HIP/AVX engine (`gfx1151`, RDNA, CDNA, CPU) | **Apache-2.0** (`engines/hip/LICENSE`, `NOTICE`) |

---

## Licensing

- **Hardware wear and liability:** see [`DISCLAIMER.md`](DISCLAIMER.md). The authors are not liable for damage to equipment.
- All original **RadiSalt-MMAScout** code (`src/`, `include/`, `tests/`, `ui/`, `models/`, `benchmarks/`, `packages/`) and FlopSter Studios MMAScout extensions are licensed under the **MIT License** ([`LICENSE`](LICENSE)).
- `engines/cuda/` preserves the upstream **MIT License** of Basalt and its third-party attributions ([`engines/cuda/LICENSE`](engines/cuda/LICENSE), [`engines/cuda/THIRD_PARTY_LICENSES`](engines/cuda/THIRD_PARTY_LICENSES)).
- `engines/hip/` is cleanly isolated and preserves the upstream **Apache License 2.0** and attributions of Radiance and the Hanover Research Windows 11 / Strix Halo port ([`engines/hip/LICENSE`](engines/hip/LICENSE), [`engines/hip/NOTICE`](engines/hip/NOTICE), root [`NOTICE`](NOTICE)).

---

*Copyright (c) 2026 FlopSter Studios (`borrowllm.com` / `BorrowGPU.com`)*
