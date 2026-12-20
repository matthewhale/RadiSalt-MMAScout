# RadiSalt-MMAScout v0.1.0

**Unified High-Speed Multi-Vendor MoE Inference Suite (NVIDIA CUDA + AMD HIP / Strix Halo)**  
*Copyright (c) 2026 FlopSter Studios (`borrowllm.com` / `BorrowGPU.com`)*

`RadiSalt-MMAScout` unifies our two verified, maximum-speed C++20 inference engines behind a single native **C++20** control-plane binary (`radisalt`), a shared model pack catalog, and unified conversion & benchmark tooling:

- **CUDA Engine (`engines/cuda`)** — Built on MIT-licensed **Basalt v0.9** + FlopSter Studios **MMAScout Gen 1–6**:
  - NVIDIA **Blackwell (`sm_120a`)** 2:4 sparse MMA (`sparse24_mma.cuh`), **Ampere (`sm_86`)** 3-tier VRAM/RAM/NVMe, and **Pascal (`sm_61`)** Tensor-Core-free NVFP4 GEMV (shared-memory E2M1 LUT + branchless IEEE E4M3 decode) & `__dp4a` INT8 GEMV
  - 3-tier DirectFile / Pinned-RAM `ScoutExpertStore`
  - Gen 6 `SharedKvRadixCache` + Multi-Swarm PCIe DMA Hot-Swap (`26.96 GB/s`, `468x` vs cold prefill, 0 leaked pages)
  - Verified **29 / 30 (96.7%) AIME 2026** on Qwen4-35B-A3B NVFP4 (`32.02 GiB`) on a single **RTX 5060 Ti 16 GB** (`307–355 tok/s`, `672.6 tok/s` 8-bot race)
- **HIP / CPU Engine (`engines/hip`)** — Built on Apache-2.0 **Radiance 2.10.1** (Windows 11 port by Hanover Research) + **MMAScout-Strix-Halo v0.7.0–v0.10.0**:
  - AMD **Strix Halo (`gfx1151`)** `libhalo` WMMA, RDNA2/3/4, CDNA, and x86-64 AVX-512/AVX2
  - Win32 DirectIO, `k8v4` KV cache, `--scout-k`, `--vram-cap`, SWA-2048 BF16 drafter KV, unique-expert telemetry
  - **Swarm-KV v0.10.0**: shared charter reuse, additive checkpoint matching, session garbage collection, and prefix save/reload across 8 concurrent sequences at 262k context
  - Verified **14 / 14** on AIME 2026 problems 1–14 on Qwen4-35B-A3B hybrid RAD2 (`39.58 GiB`)

---

## Architecture

![CUDA MMAScout Architecture](docs/assets/cuda-mmascout-architecture.png)

![HIP Strix Halo Architecture](docs/assets/hip-strix-halo-architecture.png)

---

## Quick Start (`radisalt` C++20 CLI)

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
```

---

## Repository Layout

| Path | Contents | License |
|---|---|---|
| `CMakeLists.txt`, `include/radisalt/`, `src/`, `tests/` | Native C++20 `radisalt` CLI, binary container inspector, catalog, converter & server dispatcher | **MIT** |
| `models/catalog.json`, `models/CATALOG.md` | Unified catalog of verified `.basalt`, `.rad` (RAD2), and `.scout` packs & recipes | **MIT** |
| `benchmarks/` | Curated CUDA/Swarm benchmark suites (`oneshot_harness`, concurrency sweep, multi-swarm hot-swap) | **MIT** |
| `packages/` | Standalone node bring-up scripts for Ampere (`RTX 3060 12 GB`) and Pascal (`GTX 1080 Ti 11 GB`) | **MIT** |
| `engines/cuda/` | Basalt v0.9 + MMAScout Gen 1–6 CUDA engine (`sm_120a`, `sm_86`, `sm_61`) | **MIT** (`engines/cuda/LICENSE`) |
| `engines/hip/` | Radiance 2.10.1 + MMAScout-Strix-Halo v0.10.0 HIP/AVX engine (`gfx1151`, RDNA, CDNA, CPU) | **Apache-2.0** (`engines/hip/LICENSE`, `NOTICE`) |

---

## Licensing

- All original **RadiSalt-MMAScout** code (`src/`, `include/`, `tests/`, `models/`, `benchmarks/`, `packages/`) and FlopSter Studios MMAScout extensions are licensed under the **MIT License** ([`LICENSE`](LICENSE)).
- `engines/cuda/` preserves the upstream **MIT License** of Basalt ([`engines/cuda/LICENSE`](engines/cuda/LICENSE), [`engines/cuda/THIRD_PARTY_LICENSES`](engines/cuda/THIRD_PARTY_LICENSES)).
- `engines/hip/` is cleanly isolated and preserves the upstream **Apache License 2.0** and attributions of Radiance and the Hanover Research Windows 11 port ([`engines/hip/LICENSE`](engines/hip/LICENSE), [`engines/hip/NOTICE`](engines/hip/NOTICE), root [`NOTICE`](NOTICE)).
