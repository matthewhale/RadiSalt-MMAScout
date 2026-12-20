#!/usr/bin/env python3
# Copyright (c) 2026 FlopSter Studios (MIT License)
"""RadiSalt-MMAScout Unified Control Panel Server (CUDA Basalt + HIP Radiance).

Zero-build-dependency local control plane providing:
  - Hardware & engine binary detection (NVIDIA CUDA sm_120a/86/61, AMD HIP gfx1151, RAM, Disk)
  - Unified model library (catalog.json + local .basalt/.rad/.scout header inspection + fit badges)
  - Resumable Hugging Face pack downloader (catalog & custom repo inspection, hf_xet support)
  - First-startup setup & local checkpoint discovery (HF safetensors / GGUF -> 1-click convert)
  - 1-click model load / switch / stop with hardware-specific presets + live engine logs + chat test
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import json
import mimetypes
import os
import platform
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_DIR = Path(__file__).resolve().parent
CATALOG_PATH = REPO_ROOT / "models" / "catalog.json"
CONFIG_PATH = UI_DIR / "config.json"


# ---------------------------------------------------------------------------
# Configuration persistence
# ---------------------------------------------------------------------------

def default_model_dirs() -> list[str]:
    candidates = [
        r"E:\Models\basalt",
        r"E:\Models",
        r"D:\LocalLLM\models",
        r"C:\Models",
        str(Path.home() / "Models"),
    ]
    found = [p for p in candidates if os.path.isdir(p)]
    if not found:
        fallback = str(REPO_ROOT / "models" / "local")
        os.makedirs(fallback, exist_ok=True)
        found = [fallback]
    return found


def default_download_dir() -> str:
    for p in (r"E:\Models\basalt", r"D:\LocalLLM\models"):
        if os.path.isdir(p):
            return p
    d = str(REPO_ROOT / "models" / "local")
    os.makedirs(d, exist_ok=True)
    return d


def load_config() -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "setup_completed": False,
        "model_dirs": default_model_dirs(),
        "download_dir": default_download_dir(),
        "scan_hf_cache": True,
        "engine_port": 8080,
        "cuda_defaults": {
            "kv": "nvfp4",
            "max_context": 262144,
            "vram_reserve_mib": 1536,
            "ple_io": "direct",
            "vision": "off",
        },
        "hip_defaults": {
            "kv": "k8v4",
            "max_context": 262144,
            "scout_k": 7,
            "vram_cap": "",
        },
    }
    if CONFIG_PATH.is_file():
        try:
            saved = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                cfg.update(saved)
        except Exception:
            pass
    return cfg


def save_config(cfg: dict[str, Any]) -> None:
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Binary header inspection (.basalt / .rad / .scout)
# ---------------------------------------------------------------------------

def inspect_container(path: str) -> dict[str, Any]:
    p = Path(path)
    info: dict[str, Any] = {
        "path": str(p),
        "filename": p.name,
        "size_bytes": 0,
        "size_gib": 0.0,
        "kind": "unknown",
        "backend": "unknown",
        "format_version": 0,
        "details": {},
    }
    try:
        st = p.stat()
        info["size_bytes"] = st.st_size
        info["size_gib"] = round(st.st_size / (1024 ** 3), 2)
        info["mtime"] = int(st.st_mtime)
    except OSError:
        return info

    try:
        with open(p, "rb") as f:
            probe = f.read(16)
            if len(probe) < 8:
                return info

            if probe[:8] == b"BASALTMF":
                f.seek(0)
                hdr = f.read(64)
                _, ver, nsec, _, part, extra = struct.unpack("<8sIIQBB", hdr[:26])
                info["kind"] = "basalt"
                info["backend"] = "cuda"
                info["format_version"] = ver
                sections = []
                for _ in range(min(nsec, 511)):
                    ent = f.read(128)
                    if len(ent) < 128:
                        break
                    name = ent[:64].split(b"\x00", 1)[0].decode("utf-8", "replace")
                    _, sz = struct.unpack("<QQ", ent[64:80])
                    sections.append({"name": name, "bytes": sz})
                info["details"] = {
                    "part": part + 1,
                    "total_parts": 1 + extra,
                    "sections": len(sections),
                    "has_dflash2": any(s["name"] == "dflash2" for s in sections),
                    "has_vision": any(s["name"] == "vision/mmproj" for s in sections),
                }
                return info

            magic32 = struct.unpack("<I", probe[:4])[0]
            if magic32 == 0x31444152:  # RAD1
                f.seek(0)
                hdr_bytes = f.read(104)
                if len(hdr_bytes) >= 72:
                    (
                        _,
                        ver,
                        _,
                        arch_off,
                        name_off,
                        quant_off,
                        recipe_off,
                        created_off,
                        str_off,
                        str_bytes,
                    ) = struct.unpack("<II8Q", hdr_bytes[:72])
                    info["kind"] = "rad2"
                    info["backend"] = "hip"
                    info["format_version"] = ver
                    if 0 < str_bytes <= (64 << 20) and str_off + str_bytes <= st.st_size:
                        f.seek(str_off)
                        blob = f.read(str_bytes)

                        def rstr(off: int) -> str:
                            if not off or off >= len(blob):
                                return ""
                            end = blob.find(b"\x00", off)
                            return blob[off : (end if end != -1 else len(blob))].decode("utf-8", "replace")

                        info["details"] = {
                            "arch": rstr(arch_off),
                            "model_name": rstr(name_off),
                            "quant": rstr(quant_off),
                            "recipe": rstr(recipe_off),
                            "created_by": rstr(created_off),
                        }
                return info

            if p.suffix.lower() == ".scout" and probe[:2] == b"PK":
                info["kind"] = "scout"
                info["backend"] = "scout"
                info["format_version"] = 1
                return info
    except OSError:
        pass
    return info


# ---------------------------------------------------------------------------
# Hardware & Hugging Face auth detection
# ---------------------------------------------------------------------------

def run_cmd_capture(cmd: list[str], timeout: int = 8) -> str:
    try:
        r = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        return (r.stdout or "").strip()
    except Exception:
        return ""


def get_system_ram_gib() -> tuple[float, float]:
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return (
                round(st.ullTotalPhys / (1024 ** 3), 2),
                round(st.ullAvailPhys / (1024 ** 3), 2),
            )
    else:
        try:
            mem: dict[str, int] = {}
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2:
                        mem[parts[0].rstrip(":")] = int(parts[1]) * 1024
            tot = mem.get("MemTotal", 0)
            avail = mem.get("MemAvailable", mem.get("MemFree", 0))
            return round(tot / (1024 ** 3), 2), round(avail / (1024 ** 3), 2)
        except Exception:
            pass
    return 0.0, 0.0


def find_engine_binaries() -> dict[str, str]:
    def first_existing(paths: list[Path]) -> str:
        for p in paths:
            if p.is_file():
                return str(p)
        return ""

    return {
        "basalt": first_existing([
            REPO_ROOT / "engines" / "cuda" / "bin" / "basalt.exe",
            REPO_ROOT / "engines" / "cuda" / "build" / "Release" / "basalt.exe",
            REPO_ROOT / "engines" / "cuda" / "bin" / "basalt",
        ]),
        "radiance": first_existing([
            REPO_ROOT / "engines" / "hip" / "build" / "bin" / "radiance.exe",
            REPO_ROOT / "engines" / "hip" / "build" / "bin" / "radiance",
            Path(r"C:\Projects\MMAScout-Strix-Halo\build\bin\radiance.exe"),
        ]),
        "rad_convert": first_existing([
            REPO_ROOT / "engines" / "hip" / "build" / "bin" / "rad-convert.exe",
            REPO_ROOT / "engines" / "hip" / "build" / "bin" / "rad-convert",
            Path(r"C:\Projects\MMAScout-Strix-Halo\build\bin\rad-convert.exe"),
        ]),
        "radisalt": first_existing([
            REPO_ROOT / "build" / "Release" / "radisalt.exe",
            REPO_ROOT / "build" / "radisalt",
        ]),
    }


def resolve_hf_token() -> str | None:
    """Prefer the cached token in ~/.cache/huggingface/token (which holds write scope)
    over a potentially stale read-only HF_TOKEN env var."""
    cache_tok = Path.home() / ".cache" / "huggingface" / "token"
    if cache_tok.is_file():
        t = cache_tok.read_text(encoding="utf-8").strip()
        if t:
            return t
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def probe_hf_auth() -> dict[str, Any]:
    res: dict[str, Any] = {"installed": False, "logged_in": False, "user": None, "orgs": [], "role": None}
    try:
        from huggingface_hub import HfApi  # type: ignore

        res["installed"] = True
        tok = resolve_hf_token()
        if not tok:
            return res
        api = HfApi(token=tok)
        info = api.whoami()
        res["logged_in"] = True
        res["user"] = info.get("name")
        res["orgs"] = [o.get("name") for o in info.get("orgs", []) if o.get("name")]
        at = (info.get("auth") or {}).get("accessToken") or {}
        res["role"] = at.get("role") or at.get("displayName")
    except Exception as e:
        res["error"] = str(e)
    return res


def probe_hardware(cfg: dict[str, Any]) -> dict[str, Any]:
    total_ram, free_ram = get_system_ram_gib()
    nvidia_gpus: list[dict[str, Any]] = []
    nv_out = run_cmd_capture([
        "nvidia-smi",
        "--query-gpu=index,name,compute_cap,memory.total,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ])
    if nv_out:
        for line in nv_out.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 6:
                try:
                    nvidia_gpus.append({
                        "index": int(parts[0]),
                        "name": parts[1],
                        "compute_cap": parts[2],
                        "vram_total_gib": round(float(parts[3]) / 1024.0, 2),
                        "vram_used_gib": round(float(parts[4]) / 1024.0, 2),
                        "vram_free_gib": round(float(parts[5]) / 1024.0, 2),
                    })
                except ValueError:
                    pass

    amd_gpus: list[dict[str, Any]] = []
    if os.name == "nt":
        amd_out = run_cmd_capture([
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'AMD|Radeon' } | ForEach-Object { $_.Name }",
        ])
        for line in amd_out.splitlines():
            if line.strip():
                is_halo = "8060" in line or "Strix" in line or "Radeon(TM) 8" in line
                amd_gpus.append({
                    "name": line.strip(),
                    "unified_memory": is_halo,
                })

    primary_backend = "cuda" if nvidia_gpus else ("hip" if amd_gpus else "cpu")
    dl_dir = cfg.get("download_dir") or default_download_dir()
    disk_free_gib = 0.0
    disk_total_gib = 0.0
    try:
        target = dl_dir if os.path.exists(dl_dir) else str(REPO_ROOT)
        usage = shutil.disk_usage(target)
        disk_total_gib = round(usage.total / (1024 ** 3), 2)
        disk_free_gib = round(usage.free / (1024 ** 3), 2)
    except OSError:
        pass

    return {
        "host": platform.node(),
        "os": f"{platform.system()} {platform.release()}",
        "primary_backend": primary_backend,
        "ram_total_gib": total_ram,
        "ram_free_gib": free_ram,
        "nvidia_gpus": nvidia_gpus,
        "amd_gpus": amd_gpus,
        "download_dir": dl_dir,
        "disk_total_gib": disk_total_gib,
        "disk_free_gib": disk_free_gib,
        "binaries": find_engine_binaries(),
        "hf": probe_hf_auth(),
    }


# ---------------------------------------------------------------------------
# Catalog + Local Model Scanning + Unconverted Checkpoint Discovery
# ---------------------------------------------------------------------------

def load_catalog_packs() -> list[dict[str, Any]]:
    if not CATALOG_PATH.is_file():
        return []
    try:
        data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        return data.get("packs", [])
    except Exception:
        return []


def compute_fit(pack_backend: str, min_vram: float, min_ram: float, hw: dict[str, Any]) -> dict[str, str]:
    nv = hw.get("nvidia_gpus") or []
    amd = hw.get("amd_gpus") or []
    ram = hw.get("ram_total_gib") or 0.0

    if pack_backend == "cuda":
        if not nv:
            return {"status": "incompatible", "label": "Requires NVIDIA CUDA GPU"}
        max_vram = max(g["vram_total_gib"] for g in nv)
        if max_vram >= min_vram * 0.94 and ram >= min_ram * 0.94:
            return {"status": "fit", "label": f"CUDA Ready ({nv[0]['name']}, {max_vram:.1f} GiB VRAM + RAM tier)"}
        if max_vram >= 7.5:
            return {"status": "tight", "label": f"Tight VRAM ({max_vram:.1f} GiB) — uses RAM/NVMe tier"}
        return {"status": "incompatible", "label": f"Needs >= {min_vram:.0f} GB VRAM"}

    if pack_backend == "hip":
        if amd:
            if any(g.get("unified_memory") for g in amd) and ram >= min_ram * 0.94:
                return {"status": "fit", "label": f"HIP Strix Halo Ready ({ram:.0f} GiB unified)"}
            return {"status": "fit", "label": f"HIP Ready ({amd[0]['name']})"}
        if ram >= min_ram * 0.94:
            return {"status": "tight", "label": "AMD HIP pack (CPU AVX fallback on this host)"}
        return {"status": "incompatible", "label": "Requires AMD HIP / Strix Halo"}

    if pack_backend == "scout":
        return {"status": "fit", "label": "Scout NVMe Lookup Map"}

    return {"status": "tight", "label": "Unknown backend"}


def build_model_inventory(cfg: dict[str, Any], hw: dict[str, Any]) -> list[dict[str, Any]]:
    catalog = load_catalog_packs()
    seen_paths: set[str] = set()
    items: list[dict[str, Any]] = []

    # Scan all configured model directories for .basalt, .rad, .scout
    local_files: dict[str, dict[str, Any]] = {}
    for d in cfg.get("model_dirs", []):
        if not os.path.isdir(d):
            continue
        for root, _, files in os.walk(d):
            # Avoid descending huge unrelated caches
            if ".cache" in root.split(os.sep):
                continue
            for fn in files:
                low = fn.lower()
                if not (low.endswith(".basalt") or low.endswith(".rad") or low.endswith(".scout")):
                    continue
                if low.endswith("-02.basalt") or low.endswith("-03.basalt"):
                    continue  # Secondary split parts are attached to -01
                full = os.path.normpath(os.path.join(root, fn))
                key = full.lower()
                if key not in local_files:
                    local_files[key] = inspect_container(full)

    # 1. Catalog packs
    for p in catalog:
        def_path = p.get("default_local_path") or ""
        matched_local = None
        if def_path and os.path.normpath(def_path).lower() in local_files:
            matched_local = local_files[os.path.normpath(def_path).lower()]
            seen_paths.add(os.path.normpath(def_path).lower())
        else:
            # Also match by hf_files filename in any configured model_dir
            hf_files = p.get("hf_files") or []
            if hf_files:
                target_name = os.path.basename(hf_files[0]).lower()
                for k, lf in local_files.items():
                    if lf["filename"].lower() == target_name:
                        matched_local = lf
                        seen_paths.add(k)
                        break

        backend = p.get("backend", "cuda")
        fit = compute_fit(backend, float(p.get("min_vram_gib", 16)), float(p.get("min_ram_gib", 32)), hw)
        items.append({
            "id": p["id"],
            "source": "catalog",
            "name": p["name"],
            "backend": backend,
            "format": p.get("format", ""),
            "size_gib": matched_local["size_gib"] if matched_local else p.get("size_gib", 0.0),
            "precision": p.get("precision", ""),
            "hardware": p.get("hardware", ""),
            "verified_scores": p.get("verified_scores", ""),
            "hf_repo": p.get("hf_repo", ""),
            "hf_files": p.get("hf_files", []),
            "installed": matched_local is not None,
            "local_path": matched_local["path"] if matched_local else "",
            "container_details": matched_local["details"] if matched_local else {},
            "recommended_flags": p.get("recommended_flags", {}),
            "fit": fit,
        })

    # 2. Extra local packs not in catalog.json
    for k, lf in sorted(local_files.items()):
        if k in seen_paths:
            continue
        backend = lf["backend"]
        fit = compute_fit(backend, 16.0 if backend == "cuda" else 32.0, 32.0, hw)
        items.append({
            "id": f"local-{uuid.uuid5(uuid.NAMESPACE_URL, lf['path']).hex[:10]}",
            "source": "local",
            "name": lf["filename"],
            "backend": backend,
            "format": lf["kind"],
            "size_gib": lf["size_gib"],
            "precision": lf["details"].get("quant") or f"Local {lf['kind'].upper()} container",
            "hardware": "Detected on local disk",
            "verified_scores": "",
            "hf_repo": "",
            "hf_files": [],
            "installed": True,
            "local_path": lf["path"],
            "container_details": lf["details"],
            "recommended_flags": {},
            "fit": fit,
        })

    return items


def dir_size_bytes(path: str) -> int:
    total = 0
    try:
        for entry in os.scandir(path):
            if entry.is_file(follow_symlinks=False):
                total += entry.stat(follow_symlinks=False).st_size
    except OSError:
        pass
    return total


def discover_convertible_checkpoints(cfg: dict[str, Any], hw: dict[str, Any]) -> list[dict[str, Any]]:
    """Find already-downloaded Hugging Face safetensors checkpoints and GGUF files
    that can be converted into .basalt, .rad, or .scout packs."""
    found: list[dict[str, Any]] = []
    seen_dirs: set[str] = set()
    primary = hw.get("primary_backend", "cuda")

    scan_roots: list[str] = []
    for d in cfg.get("model_dirs", []):
        if os.path.isdir(d):
            scan_roots.append(d)
            parent = os.path.dirname(d.rstrip("\\/"))
            if parent and os.path.isdir(parent) and parent not in scan_roots and len(parent) > 4:
                scan_roots.append(parent)
    if cfg.get("scan_hf_cache", True):
        hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
        if hf_hub.is_dir():
            scan_roots.append(str(hf_hub))

    def inspect_hf_dir(dpath: str, label_override: str = "") -> None:
        norm = os.path.normpath(dpath).lower()
        if norm in seen_dirs:
            return
        cfg_file = os.path.join(dpath, "config.json")
        if not os.path.isfile(cfg_file):
            return
        has_weights = any(
            fn.endswith(".safetensors") or fn == "model.safetensors.index.json"
            for fn in os.listdir(dpath)
        )
        if not has_weights:
            return
        seen_dirs.add(norm)
        arch = "unknown"
        model_type = "unknown"
        try:
            j = json.loads(Path(cfg_file).read_text(encoding="utf-8"))
            archs = j.get("architectures") or []
            arch = archs[0] if archs else j.get("model_type", "unknown")
            model_type = j.get("model_type", "unknown")
        except Exception:
            pass
        sz = dir_size_bytes(dpath)
        name = label_override or os.path.basename(dpath)
        rec_target = "hip" if primary == "hip" else "cuda"
        safe_name = name.replace("/", "-").replace("\\", "-")
        found.append({
            "id": uuid.uuid5(uuid.NAMESPACE_URL, norm).hex[:10],
            "name": name,
            "path": os.path.normpath(dpath),
            "source_kind": "hf_safetensors",
            "arch": arch,
            "model_type": model_type,
            "size_gib": round(sz / (1024 ** 3), 2),
            "recommended_target": rec_target,
            "suggested_out_name": f"{safe_name}-MMAScout.{'rad' if rec_target == 'hip' else 'basalt'}",
        })

    for root in scan_roots:
        if not os.path.isdir(root):
            continue
        # Special handling for HF cache models--org--repo/snapshots/<hash>
        if os.path.basename(root) == "hub" and "huggingface" in root.lower():
            for model_dir in glob.glob(os.path.join(root, "models--*")):
                snaps = glob.glob(os.path.join(model_dir, "snapshots", "*"))
                if snaps:
                    snaps.sort(key=lambda s: os.path.getmtime(s), reverse=True)
                    pretty = os.path.basename(model_dir).replace("models--", "").replace("--", "/")
                    inspect_hf_dir(snaps[0], label_override=pretty)
            continue

        # Direct child directories (depth <= 2)
        try:
            for entry in os.scandir(root):
                if entry.is_dir(follow_symlinks=False):
                    if entry.name.startswith("."):
                        continue
                    inspect_hf_dir(entry.path)
                    # Also check GGUFs one level down
                    try:
                        for sub in os.scandir(entry.path):
                            if sub.is_file(follow_symlinks=False) and sub.name.lower().endswith(".gguf"):
                                norm = os.path.normpath(sub.path).lower()
                                if norm not in seen_dirs:
                                    seen_dirs.add(norm)
                                    st = sub.stat(follow_symlinks=False)
                                    stem = Path(sub.name).stem
                                    found.append({
                                        "id": uuid.uuid5(uuid.NAMESPACE_URL, norm).hex[:10],
                                        "name": sub.name,
                                        "path": os.path.normpath(sub.path),
                                        "source_kind": "gguf",
                                        "arch": "GGUF",
                                        "model_type": "gguf",
                                        "size_gib": round(st.st_size / (1024 ** 3), 2),
                                        "recommended_target": "cuda",
                                        "suggested_out_name": f"{stem}-MMAScout.basalt",
                                    })
                    except OSError:
                        pass
                elif entry.is_file(follow_symlinks=False) and entry.name.lower().endswith(".gguf"):
                    norm = os.path.normpath(entry.path).lower()
                    if norm not in seen_dirs:
                        seen_dirs.add(norm)
                        st = entry.stat(follow_symlinks=False)
                        stem = Path(entry.name).stem
                        found.append({
                            "id": uuid.uuid5(uuid.NAMESPACE_URL, norm).hex[:10],
                            "name": entry.name,
                            "path": os.path.normpath(entry.path),
                            "source_kind": "gguf",
                            "arch": "GGUF",
                            "model_type": "gguf",
                            "size_gib": round(st.st_size / (1024 ** 3), 2),
                            "recommended_target": "cuda",
                            "suggested_out_name": f"{stem}-MMAScout.basalt",
                        })
        except OSError:
            pass

    found.sort(key=lambda x: x["size_gib"], reverse=True)
    return found


# ---------------------------------------------------------------------------
# Managed Engine Process Controller
# ---------------------------------------------------------------------------

class EngineManager:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.proc: subprocess.Popen[str] | None = None
        self.active: dict[str, Any] = {
            "running": False,
            "model_id": None,
            "model_name": None,
            "model_path": None,
            "backend": None,
            "port": 8080,
            "command": "",
            "started_at": None,
            "exit_code": None,
        }
        self.logs: deque[str] = deque(maxlen=400)

    def _reader(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            with self.lock:
                self.logs.append(line.rstrip("\r\n"))
        rc = proc.wait()
        with self.lock:
            if self.proc is proc:
                self.active["running"] = False
                self.active["exit_code"] = rc
                self.logs.append(f"[radisalt-ui] Engine exited with code {rc}")

    def stop(self) -> dict[str, Any]:
        with self.lock:
            proc = self.proc
            self.proc = None
            self.active["running"] = False
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=8)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        return self.status()

    def load(
        self,
        model_id: str,
        model_name: str,
        model_path: str,
        backend: str,
        options: dict[str, Any],
    ) -> dict[str, Any]:
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Model file not found on disk: {model_path}")

        self.stop()

        bins = find_engine_binaries()
        port = int(options.get("port", 8080))
        max_ctx = int(options.get("max_context", 262144))

        if backend == "cuda":
            exe = bins["basalt"]
            if not exe:
                raise RuntimeError("CUDA engine binary (basalt.exe) not found. Build engines/cuda first.")
            kv = str(options.get("kv") or "nvfp4")
            ple_io = str(options.get("ple_io") or "direct")
            vram_res = int(options.get("vram_reserve_mib", 1536))
            vision = str(options.get("vision") or "off")
            cmd = [
                exe, "serve",
                "--model", model_path,
                "--port", str(port),
                "--kv", kv,
                "--max-context", str(max_ctx),
                "--ple-io", ple_io,
                "--vram-reserve-mib", str(vram_res),
            ]
            if vision == "dynamic":
                cmd += ["--vision", "dynamic"]
        elif backend == "hip":
            exe = bins["radiance"]
            if not exe:
                raise RuntimeError("HIP engine binary (radiance.exe) not found. Build engines/hip first.")
            kv = str(options.get("kv") or "k8v4")
            scout_k = int(options.get("scout_k", 7))
            vram_cap = str(options.get("vram_cap") or "").strip()
            cmd = [
                exe,
                "--model", model_path,
                "--port", str(port),
                "--kv-cache-dtype", kv,
                "--max-model-len", str(max_ctx),
                "--scout-k", str(scout_k),
            ]
            if vram_cap:
                cmd += ["--vram-cap", vram_cap]
        else:
            raise ValueError(f"Unsupported backend for serving: {backend}")

        with self.lock:
            self.logs.clear()
            self.logs.append(f"[radisalt-ui] Launching: {' '.join(cmd)}")
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                cwd=str(REPO_ROOT),
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            self.proc = proc
            self.active = {
                "running": True,
                "model_id": model_id,
                "model_name": model_name,
                "model_path": model_path,
                "backend": backend,
                "port": port,
                "command": " ".join(cmd),
                "started_at": time.time(),
                "exit_code": None,
            }
            threading.Thread(target=self._reader, args=(proc,), daemon=True).start()

        return self.status()

    def status(self) -> dict[str, Any]:
        with self.lock:
            st = dict(self.active)
            if self.proc is not None and self.proc.poll() is not None:
                st["running"] = False
                st["exit_code"] = self.proc.returncode
            return st

    def get_logs(self) -> list[str]:
        with self.lock:
            return list(self.logs)


# ---------------------------------------------------------------------------
# Hugging Face Download Manager
# ---------------------------------------------------------------------------

class DownloadManager:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.jobs: dict[str, dict[str, Any]] = {}
        self.cancel_flags: dict[str, threading.Event] = {}

    def list_jobs(self) -> list[dict[str, Any]]:
        with self.lock:
            return [dict(j) for j in self.jobs.values()]

    def cancel(self, job_id: str) -> bool:
        with self.lock:
            ev = self.cancel_flags.get(job_id)
            if ev:
                ev.set()
                if job_id in self.jobs and self.jobs[job_id]["status"] in ("queued", "downloading"):
                    self.jobs[job_id]["status"] = "cancelled"
                return True
        return False

    def start(self, repo_id: str, files: list[str], dest_dir: str, pack_id: str = "") -> dict[str, Any]:
        if not repo_id or not files:
            raise ValueError("repo_id and non-empty files list are required")
        os.makedirs(dest_dir, exist_ok=True)
        job_id = uuid.uuid4().hex[:10]
        cancel_ev = threading.Event()
        job = {
            "id": job_id,
            "pack_id": pack_id,
            "repo_id": repo_id,
            "files": list(files),
            "dest_dir": dest_dir,
            "status": "queued",
            "current_file": files[0],
            "files_done": 0,
            "files_total": len(files),
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "percent": 0.0,
            "error": "",
            "started_at": time.time(),
            "finished_at": None,
        }
        with self.lock:
            self.jobs[job_id] = job
            self.cancel_flags[job_id] = cancel_ev

        threading.Thread(target=self._worker, args=(job_id, cancel_ev), daemon=True).start()
        return dict(job)

    def _worker(self, job_id: str, cancel_ev: threading.Event) -> None:
        try:
            from huggingface_hub import HfApi, hf_hub_download  # type: ignore
        except ImportError:
            with self.lock:
                self.jobs[job_id]["status"] = "error"
                self.jobs[job_id]["error"] = "huggingface_hub is not installed (run: pip install huggingface_hub hf_xet)"
            return

        with self.lock:
            job = self.jobs[job_id]
            repo_id = job["repo_id"]
            files = list(job["files"])
            dest_dir = job["dest_dir"]
            job["status"] = "downloading"

        tok = resolve_hf_token()
        try:
            api = HfApi(token=tok)
            tree = list(api.list_repo_tree(repo_id=repo_id, repo_type="model", recursive=True))
            size_map = {getattr(t, "path", ""): getattr(t, "size", 0) or 0 for t in tree}
            total_expected = sum(size_map.get(fn, 0) for fn in files)

            # Free disk space check
            free_bytes = shutil.disk_usage(dest_dir).free
            if total_expected > 0 and free_bytes < total_expected:
                need_gib = total_expected / (1024 ** 3)
                have_gib = free_bytes / (1024 ** 3)
                raise RuntimeError(f"Not enough disk space in {dest_dir}: need {need_gib:.2f} GiB, only {have_gib:.2f} GiB free")

            with self.lock:
                self.jobs[job_id]["total_bytes"] = total_expected

            done_bytes_base = 0
            for idx, fn in enumerate(files):
                if cancel_ev.is_set():
                    with self.lock:
                        self.jobs[job_id]["status"] = "cancelled"
                    return
                with self.lock:
                    self.jobs[job_id]["current_file"] = fn
                    self.jobs[job_id]["files_done"] = idx

                # Download directly into dest_dir (hf_hub_download resumes automatically)
                hf_hub_download(
                    repo_id=repo_id,
                    filename=fn,
                    local_dir=dest_dir,
                    token=tok,
                )
                done_bytes_base += size_map.get(fn, 0)
                with self.lock:
                    self.jobs[job_id]["files_done"] = idx + 1
                    self.jobs[job_id]["downloaded_bytes"] = done_bytes_base
                    if total_expected > 0:
                        self.jobs[job_id]["percent"] = round(min(100.0, done_bytes_base * 100.0 / total_expected), 1)
                    else:
                        self.jobs[job_id]["percent"] = round((idx + 1) * 100.0 / len(files), 1)

            with self.lock:
                self.jobs[job_id]["status"] = "completed"
                self.jobs[job_id]["percent"] = 100.0
                self.jobs[job_id]["finished_at"] = time.time()
        except Exception as e:
            with self.lock:
                self.jobs[job_id]["status"] = "error"
                self.jobs[job_id]["error"] = str(e)
                self.jobs[job_id]["finished_at"] = time.time()


# ---------------------------------------------------------------------------
# Conversion Job Manager (First-Startup / Local Checkpoints -> .basalt/.rad/.scout)
# ---------------------------------------------------------------------------

class ConversionManager:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.jobs: dict[str, dict[str, Any]] = {}
        self.procs: dict[str, subprocess.Popen[str]] = {}

    def list_jobs(self) -> list[dict[str, Any]]:
        with self.lock:
            out = []
            for j in self.jobs.values():
                c = dict(j)
                c["logs"] = list(j["logs"])[-80:]
                out.append(c)
            return out

    def cancel(self, job_id: str) -> bool:
        with self.lock:
            p = self.procs.get(job_id)
            if p and p.poll() is None:
                try:
                    p.terminate()
                except Exception:
                    pass
                self.jobs[job_id]["status"] = "cancelled"
                return True
        return False

    def start(self, source_path: str, source_kind: str, target: str, out_path: str) -> dict[str, Any]:
        if not os.path.exists(source_path):
            raise FileNotFoundError(f"Source checkpoint not found: {source_path}")
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

        bins = find_engine_binaries()
        if target == "cuda":
            script = str(REPO_ROOT / "engines" / "cuda" / "tools" / "convert" / "convert.py")
            if source_kind == "gguf":
                cmd = [sys.executable, "-u", script, "--gguf", source_path, "--out", out_path, "--force"]
            else:
                cmd = [sys.executable, "-u", script, "--checkpoint", source_path, "--out", out_path, "--force"]
        elif target == "hip":
            rad_conv = bins["rad_convert"]
            if not rad_conv:
                raise RuntimeError("rad-convert.exe not found. Build engines/hip first.")
            r1 = str(REPO_ROOT / "engines" / "hip" / "data" / "recipes" / "qwen4-35b-a3b-df2.recipe")
            r2 = str(REPO_ROOT / "engines" / "hip" / "data" / "recipes" / "qwen4-35b-a3b-mmascout-df2.recipe")
            cmd = [rad_conv, source_path, "--recipe", r1, "--recipe", r2, "-o", out_path]
        elif target == "scout":
            script = str(REPO_ROOT / "engines" / "cuda" / "tools" / "convert" / "scout_map.py")
            cmd = [sys.executable, "-u", script, "--model", source_path, "--out", out_path, "--sparse24", "--keep-bookend-bf16"]
        else:
            raise ValueError(f"Unknown conversion target: {target}")

        job_id = uuid.uuid4().hex[:10]
        job: dict[str, Any] = {
            "id": job_id,
            "source_path": source_path,
            "target": target,
            "out_path": out_path,
            "command": " ".join(cmd),
            "status": "running",
            "started_at": time.time(),
            "finished_at": None,
            "exit_code": None,
            "logs": deque(maxlen=250),
        }
        job["logs"].append(f"[convert] {' '.join(cmd)}")

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=str(REPO_ROOT),
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        with self.lock:
            self.jobs[job_id] = job
            self.procs[job_id] = proc

        def _watch() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                with self.lock:
                    job["logs"].append(line.rstrip("\r\n"))
            rc = proc.wait()
            with self.lock:
                job["exit_code"] = rc
                job["finished_at"] = time.time()
                if job["status"] != "cancelled":
                    job["status"] = "completed" if rc == 0 else "error"

        threading.Thread(target=_watch, daemon=True).start()
        return {k: (list(v) if isinstance(v, deque) else v) for k, v in job.items()}


# ---------------------------------------------------------------------------
# Global state & HTTP Handler
# ---------------------------------------------------------------------------

CONFIG = load_config()
ENGINE = EngineManager()
DOWNLOADS = DownloadManager()
CONVERSIONS = ConversionManager()


class ControlPanelHandler(BaseHTTPRequestHandler):
    server_version = "RadiSaltControlPanel/0.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        # Quiet routine polling logs
        pass

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _serve_static(self, rel_path: str) -> None:
        if rel_path in ("", "/"):
            rel_path = "index.html"
        rel_path = rel_path.lstrip("/")
        full = (UI_DIR / rel_path).resolve()
        if not str(full).startswith(str(UI_DIR.resolve())) or not full.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        ctype, _ = mimetypes.guess_type(str(full))
        data = full.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        try:
            if path == "/api/hardware":
                return self._send_json(probe_hardware(CONFIG))
            if path == "/api/config":
                return self._send_json(CONFIG)
            if path == "/api/models":
                hw = probe_hardware(CONFIG)
                return self._send_json({
                    "hardware": hw,
                    "models": build_model_inventory(CONFIG, hw),
                    "engine": ENGINE.status(),
                })
            if path == "/api/discover":
                hw = probe_hardware(CONFIG)
                return self._send_json({
                    "checkpoints": discover_convertible_checkpoints(CONFIG, hw),
                    "download_dir": CONFIG.get("download_dir"),
                    "primary_backend": hw.get("primary_backend"),
                })
            if path == "/api/downloads":
                return self._send_json({"jobs": DOWNLOADS.list_jobs()})
            if path == "/api/conversions":
                return self._send_json({"jobs": CONVERSIONS.list_jobs()})
            if path == "/api/engine/status":
                return self._send_json(ENGINE.status())
            if path == "/api/engine/logs":
                return self._send_json({"logs": ENGINE.get_logs()})

            return self._serve_static(path)
        except Exception as e:
            self._send_json({"error": str(e)}, status=500)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json()

            if path == "/api/config":
                for k in ("setup_completed", "model_dirs", "download_dir", "scan_hf_cache", "engine_port", "cuda_defaults", "hip_defaults"):
                    if k in body:
                        CONFIG[k] = body[k]
                save_config(CONFIG)
                return self._send_json(CONFIG)

            if path == "/api/hf/token":
                token = str(body.get("token") or "").strip()
                if not token:
                    return self._send_json({"error": "Token is required"}, status=400)
                tok_file = Path.home() / ".cache" / "huggingface" / "token"
                tok_file.parent.mkdir(parents=True, exist_ok=True)
                tok_file.write_text(token, encoding="utf-8")
                return self._send_json(probe_hf_auth())

            if path == "/api/hf/inspect":
                repo_id = str(body.get("repo_id") or "").strip()
                if not repo_id:
                    return self._send_json({"error": "repo_id is required"}, status=400)
                from huggingface_hub import HfApi  # type: ignore

                api = HfApi(token=resolve_hf_token())
                tree = list(api.list_repo_tree(repo_id=repo_id, repo_type="model", recursive=True))
                files = []
                for item in tree:
                    p = getattr(item, "path", "")
                    sz = getattr(item, "size", 0) or 0
                    if p.lower().endswith((".basalt", ".rad", ".scout", ".gguf")):
                        files.append({"path": p, "size_bytes": sz, "size_gib": round(sz / (1024 ** 3), 2)})
                return self._send_json({"repo_id": repo_id, "files": files})

            if path == "/api/downloads":
                repo_id = str(body.get("repo_id") or "").strip()
                files = body.get("files") or []
                dest_dir = str(body.get("dest_dir") or CONFIG.get("download_dir") or default_download_dir())
                pack_id = str(body.get("pack_id") or "")
                job = DOWNLOADS.start(repo_id, files, dest_dir, pack_id=pack_id)
                return self._send_json(job, status=202)

            if path == "/api/convert":
                source_path = str(body.get("source_path") or "").strip()
                source_kind = str(body.get("source_kind") or "hf_safetensors")
                target = str(body.get("target") or "cuda")
                out_name = str(body.get("out_name") or "").strip()
                dest_dir = str(body.get("dest_dir") or CONFIG.get("download_dir") or default_download_dir())
                if not out_name:
                    ext = "rad" if target == "hip" else ("scout" if target == "scout" else "basalt")
                    out_name = f"{Path(source_path).stem}-MMAScout.{ext}"
                out_path = os.path.join(dest_dir, out_name)
                job = CONVERSIONS.start(source_path, source_kind, target, out_path)
                return self._send_json(job, status=202)

            if path == "/api/engine/load":
                st = ENGINE.load(
                    model_id=str(body.get("model_id") or ""),
                    model_name=str(body.get("model_name") or ""),
                    model_path=str(body.get("model_path") or ""),
                    backend=str(body.get("backend") or "cuda"),
                    options=body.get("options") or {},
                )
                return self._send_json(st)

            if path == "/api/engine/stop":
                return self._send_json(ENGINE.stop())

            if path == "/api/models/delete":
                target_path = str(body.get("path") or "").strip()
                st = ENGINE.status()
                if st["running"] and st.get("model_path") and os.path.normpath(st["model_path"]).lower() == os.path.normpath(target_path).lower():
                    return self._send_json({"error": "Cannot delete a currently loaded model. Stop it first."}, status=409)
                if not target_path or not os.path.isfile(target_path):
                    return self._send_json({"error": "File not found"}, status=404)
                if not target_path.lower().endswith((".basalt", ".rad", ".scout")):
                    return self._send_json({"error": "Refusing to delete non-model file"}, status=400)
                os.remove(target_path)
                return self._send_json({"deleted": target_path})

            if path == "/api/chat":
                st = ENGINE.status()
                if not st["running"]:
                    return self._send_json({"error": "No model is currently loaded."}, status=400)
                url = f"http://127.0.0.1:{st['port']}/v1/chat/completions"
                req_data = json.dumps({
                    "model": st.get("model_name") or "default",
                    "messages": body.get("messages") or [{"role": "user", "content": str(body.get("prompt") or "")}],
                    "max_tokens": int(body.get("max_tokens", 256)),
                    "temperature": float(body.get("temperature", 0.7)),
                    "stream": False,
                }).encode("utf-8")
                req = urllib.request.Request(url, data=req_data, headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=180) as resp:
                    return self._send_json(json.loads(resp.read().decode("utf-8")))

            return self._send_json({"error": f"Unknown endpoint: {path}"}, status=404)
        except urllib.error.URLError as e:
            self._send_json({"error": f"Engine connection failed (still loading?): {e}"}, status=502)
        except Exception as e:
            self._send_json({"error": str(e)}, status=500)

    def do_DELETE(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if path.startswith("/api/downloads/"):
            jid = path.split("/")[-1]
            return self._send_json({"cancelled": DOWNLOADS.cancel(jid)})
        if path.startswith("/api/conversions/"):
            jid = path.split("/")[-1]
            return self._send_json({"cancelled": CONVERSIONS.cancel(jid)})
        self._send_json({"error": "Not found"}, status=404)


def main() -> int:
    ap = argparse.ArgumentParser(description="RadiSalt-MMAScout Unified Control Panel")
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8787, help="Port (default: 8787)")
    args = ap.parse_args()

    srv = ThreadingHTTPServer((args.host, args.port), ControlPanelHandler)
    print(f"RadiSalt-MMAScout Control Panel listening on http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...", flush=True)
    finally:
        ENGINE.stop()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
