# Strix Halo (Radiance HIP / `.rad`) — Unified Studio UI Integration Guide

> **Handoff brief for the AMD Strix Halo (`gfx1151`) Cursor session.**  
> Pull `main` from [RadiSalt-MMAScout](https://github.com/matthewhale/RadiSalt-MMAScout) — the unified Studio frontend (`http://127.0.0.1:8089/`) and universal engine backend (`http://127.0.0.1:8095/`) are already wired for `.basalt` (RadiSalt CUDA), `.rad` (Radiance HIP), and `.gguf` (`llama.cpp`). Use this doc to verify and complete the Radiance HIP side on real Strix Halo hardware.

---

## 1. Architecture Overview

| Layer | Port | Entry Point | Responsibility |
| --- | :---: | --- | --- |
| **Unified MMAScout Studio UI** | `8089` | `tools/mmascout_studio.py` | Single frontend for **Local Models**, **Presets & Downloads**, **Chat**, **Live Engine Telemetry**, and **Bookend Splicer**. Proxies `/v1/*` with line-by-line SSE passthrough to port `8095`. |
| **Universal Engine Backend** | `8095` | `start_local_server()` in `tools/mmascout_studio.py` | Launches whichever engine matches the selected model format: **RadiSalt CUDA (`basalt.exe`)** for `.basalt`, **Radiance HIP (`radiance.exe` / `radiance`)** for `.rad`, or **`llama-server`** for `.gguf`. |

### Two Supported Model Modes (Both Launchable)
1. **`MMAScout Bookends`** — Spliced packs (`DF2`, `2L-MXFP4`, `MX8-Bookends`, `1L–4L`) running with both high-precision bookends and full engine optimizations.
2. **`Stock Quant (Engine Only)`** — Original `.rad`, `.basalt`, or `.gguf` quants running directly in the engine with all engine features (WMMA / `libhalo`, `k8v4` KV, DFlash2 / MTP, OpenAI API) without bookend layers.

---

## 2. What Is Already Implemented on `main` (`5e99689`)

### `tools/mmascout_studio.py`
- **`detect_hardware()`:**
  - Detects AMD ROCm / Strix Halo (`amd-rocm`), NVIDIA CUDA (`nvidia-blackwell`, `nvidia-hopper`, `nvidia-ampere`, `nvidia-turing`, `nvidia-pascal`), and `cpu`.
  - On Strix Halo (`amd-rocm`), sets `supported_formats = ["rad", "gguf"]` (automatically hides NVIDIA `.basalt` packs).
- **`scan_local_models()`:**
  - Collapses multi-shard files (`-00001-of-00002`, `-01/-02`, `.part*`) into **one clean model card** pointing at shard 1 with summed `GiB`.
  - Filters out `mmproj`, `.tmp`/`.incomplete`, donor `safetensors`, and hardware-incompatible formats by default.
  - Tags each model with its **working engine** (`RadiSalt HIP (ROCm)` / `llama.cpp (ROCm)` / `RadiSalt CUDA (basalt)`) and **mode badge** (`MMAScout Bookends` vs `Stock Quant (Engine Only)`).
- **`find_radiance_engine()`:**
  - Searches:
    1. `engines/hip/build/bin/radiance(.exe)`
    2. `engines/hip/bin/radiance(.exe)`
    3. `C:\Projects\MMAScout-Strix-Halo\build\bin\radiance.exe`
    4. `radiance` / `radiance.exe` on `PATH`
- **`start_local_server()` (`.rad` branch):**
  - Launches `radiance --model <path.rad> --host 127.0.0.1 --port 8095 --served-model-name <stem>` and streams stdout/stderr live to the Studio UI.
- **`renderLocalModels()`:**
  - Displays clean Model Name, Working Engine badge, Mode badge, size, and one-click **`Serve & Chat`** for `.rad`, `.basalt`, and `.gguf`.

### `models/bookend_presets.json`
- Includes **`qwen4-35b-df2-strix-halo-rad`** (`Qwen4-35B-A3B-MMAScout-DF2.rad`, `39.58 GiB`, `supported_hw: ["amd-rocm"]`, `FlopSterStudios/RadiSalt-MMAScout`), shown automatically at the top of **Presets & Downloads** on Strix Halo.

### `engines/hip/`
- Full Windows 11 / AMD Strix Halo (`gfx1151`) Radiance HIP source + build scripts (`CMakeLists.txt`, `CMakePresets.json`, `scripts/launch-mmascout-window.ps1`).

---

## 3. Checklist for the Strix Halo Cursor Session

Run these checks on the Strix Halo box after `git pull origin main`:

1. **Verify Hardware Detection & Model Scan:**
   ```bash
   python -c "import sys; sys.path.insert(0, 'tools'); import mmascout_studio as S; print(S.detect_hardware()); print(len(S.scan_local_models()['models']))"
   ```
   - Confirm `has_amd_rocm == True`, `supported_formats == ["rad", "gguf"]`, and local `.rad` models appear cleanly with `RadiSalt HIP (ROCm)` + correct `MMAScout Bookends` / `Stock Quant (Engine Only)` badges.
   - If the Strix Halo box stores `.rad` models in a custom folder not yet in `_candidate_scan_roots()`, add that folder to `_candidate_scan_roots()` in `tools/mmascout_studio.py`.

2. **Verify `radiance.exe` Launch Flags (`start_local_server()`):**
   - Test clicking **Serve & Chat** on a local `.rad` model at `http://127.0.0.1:8089/`.
   - Confirm whether `radiance.exe` accepts `--model <path> --host 127.0.0.1 --port 8095 --served-model-name <stem>` directly on Windows, or if it needs a generated YAML `--config` (matching `engines/hip/scripts/launch-mmascout-window.ps1` with `k8v4` KV, DFlash2 `K=7`, `--max-num-seqs`, etc.). Update the `is_rad` branch in `start_local_server()` if flags/YAML differ.

3. **Verify Live Telemetry Probe (`/engine/` & `/api/mmascout/server/status`):**
   - Confirm Studio's universal backend probe on port `8095` reads Radiance's `/stats`, `/metrics`, and `/v1/models` endpoints cleanly (showing active slots, KV usage, RAM/VRAM, and live tok/s in the unified UI).

4. **Verify Streaming Chat + OpenAI API Passthrough:**
   - Test streaming a prompt through Studio (`http://127.0.0.1:8089/`) on both:
     - an **MMAScout Bookend `.rad`** (`Qwen4-35B-A3B-MMAScout-DF2.rad`)
     - a **Stock Quant `.rad`** (engine-only mode)
   - Confirm line-by-line SSE streaming, reasoning/thinking blocks, and tok/s counter all render cleanly.

5. **Commit & Push Any Strix Halo Fixes to `origin/main`:**
   - Keep changes scoped to `tools/mmascout_studio.py`, `models/bookend_presets.json`, or `engines/hip/` so both NVIDIA CUDA and AMD Strix Halo stay unified on `main`.
