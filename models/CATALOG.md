# RadiSalt-MMAScout Converted Model Catalog

This catalog tracks all verified pre-converted model packs across both engines (**`.basalt`** for NVIDIA CUDA and **`.rad` RAD2** for AMD HIP / Strix Halo) as well as **`.scout`** NVMe lookup maps.

Pre-converted packs are hosted in a single unified Hugging Face repository: **[`FlopSterStudios/RadiSalt-MMAScout`](https://huggingface.co/FlopSterStudios/RadiSalt-MMAScout)** organized under `nvidia/<model-slug>/` and `amd/<model-slug>/`.

Use `radisalt catalog` to list these packs from the CLI, `radisalt ui` to download and launch them with one click, `radisalt inspect <file>` to inspect any `.basalt`, `.rad`, or `.scout` container header natively in C++20, or `radisalt convert --pack <id> --dry-run` to preview exact conversion commands.

## Container Formats Summary

| Format | Magic | Engine / Backend | Converter | Primary Weight Encodings |
|---|---|---|---|---|
| **`.basalt`** (v2 single / v3 split) | `BASALTMF` | `engines/cuda` (Basalt + MMAScout) | `engines/cuda/tools/convert/convert.py` | NVFP4 (E2M1 g16) routed experts, optional MXFP8 bookend splice (`0,1,38,39`), NVFP4 KV cache |
| **`.rad`** (RAD2) | `RAD1` + ver `2` | `engines/hip` (Radiance + Strix Halo) | `rad-convert` (`engines/hip`) | 4-bit `w4nl` (g64, FWHT128) routed experts, INT8 g128 FWHT128 attn/GDN/shared, FP8 N-gram, 2-bit DFlash2, `k8v4` KV |
| **`.scout`** (v1) | PyTorch zip/pickle | Scout Lookup Mode | `engines/cuda/tools/convert/scout_map.py` | NVMe BF16 safetensors byte offsets + FP4 / 2:4 Sparse FP4 scout tensors |

## Verified Packs

### 1. `qwen4-35b-a3b-nvfp4-cuda` (`32.02 GiB`, `.basalt`)
- **Hardware:** NVIDIA Blackwell `sm_120a` (RTX 5060 Ti 16 GB+), Ampere `sm_86`, Pascal `sm_61`
- **Encoding:** NVFP4 routed experts + high-precision attention trunk + `--kv nvfp4` (`262,144` context)
- **Verified Results (Single RTX 5060 Ti 16 GB + 64 GB RAM):**
  - **AIME 2026 (Uncapped):** **29 / 30 (96.7%)** at `307–355 tok/s` (`14.6 GiB` VRAM)
  - **8-Bot Parallel One-Shot Race:** **100/100** at **`672.6 tok/s`** aggregate
  - **32-Bot Swarm Concurrency:** `1.53M` effective swarm context at **`492.7 tok/s`** aggregate
  - **Gen 6 PCIe DMA Hot-Swap:** `26.96 GB/s` DMA (`4.38 ms` for 16k = **468x** vs cold prefill, 0 leaked pages)

### 2. `qwen4-35b-a3b-nvfp4-mx8-cuda` (`35.19 GiB`, `.basalt`)
- **Hardware:** NVIDIA Blackwell `sm_120a`
- **Encoding:** Base NVFP4 pack spliced with **MXFP8** experts on bookend layers `0, 1, 38, 39` from BF16
- **Splice Command:**
  ```powershell
  python engines/cuda/tools/convert/convert.py `
    --splice <BASE_NVFP4.basalt> `
    --checkpoint <HF_BF16_DIR> `
    --experts-mxfp8 0,1,38,39 `
    --out Qwen4-35B-A3B-NVFP4-MX8-MMAScout.basalt --force
  ```

### 3. `qwen4-35b-a3b-mmascout-df2-hip` (`39.58 GiB`, `.rad` RAD2)
- **Hardware:** AMD Strix Halo `gfx1151` (Ryzen AI Max+ 395, 128 GB unified memory), RDNA3/4, x86 AVX
- **Encoding (`engines/hip/data/recipes/qwen4-35b-a3b-mmascout-df2.recipe` + `qwen4-35b-a3b-df2.recipe`):**
  - Routed MoE experts: 4-bit `w4nl`, group 64, FWHT128 (`15.47 GiB`, 20,480 tensors)
  - Dense attention, GDN/SSM, shared experts: INT8, group 128, FWHT128 (`1.59 GiB`)
  - Output head: INT8, group 128 (`492.58 MiB`)
  - N-gram table: FP8 E4M3 (`19.07 GiB`)
  - Embeddings, routers, hyper-connections, small projections: BF16 (`2.75 GiB`)
  - DFlash2 draft head: 2-bit (`132.62 MiB`)
- **Conversion Command:**
  ```powershell
  rad-convert <HF_BF16_DIR> `
    --draft-model <DFLASH2_HF_DIR> `
    --recipe engines/hip/data/recipes/qwen4-35b-a3b-df2.recipe `
    --recipe engines/hip/data/recipes/qwen4-35b-a3b-mmascout-df2.recipe `
    -o qwen4-35b-a3b-mmascout-df2.rad
  ```
- **Verified Results:** AIME 2026 **14/14** on problems 1–14 (`k8v4` KV + DFlash2 K=7); Swarm-KV v0.10.0 pass (`8` sequences, `262,144` context).

### 4. `deepseek-v4.1-flash-1214-cuda` (`475.67 GiB`, 2-part `.basalt`)
- **Files:** `DeepSeek-V4.1-Flash-1214-01.basalt` (`268.96 GiB`) + `-02.basalt` (`206.71 GiB`)
- **Hardware:** NVIDIA Blackwell `sm_120a` with 3-tier VRAM / Pinned RAM / NVMe DirectIO streaming.

### 5. `inkling-2-mini-nvfp4-mx8-cuda` (`18.26 GiB`, `.basalt`)
- **Hardware:** NVIDIA Blackwell `sm_120a` / Ampere `sm_86`.

### 6. `scout-lookup-map` (`.scout`)
- **Command:**
  ```powershell
  python engines/cuda/tools/convert/scout_map.py `
    --model <HF_BF16_DIR> --out <MODEL.scout> --sparse24 --keep-bookend-bf16
  ```
