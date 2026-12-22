"""MMAScout Unified Studio — Engine-Agnostic Web UI & API (`tools/mmascout_studio.py`).

Works BOTH:
  1. Standalone on ANY machine (GTX 1080 / 2080 Ti / 3080 Ti / RTX 50-series / 4x DGX Spark / AMD Strix Halo):
       python tools/mmascout_studio.py --port 8088 --open
  2. Embedded inside RadiSalt's serve.server at /studio and /api/mmascout/*.

Lets users inspect any .gguf or .basalt model, download published presets (16-stream parallel),
and splice low-quant bases + high-quant bookends from one unified browser UI.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

STUDIO_VERSION = "v0.2.0"


def _urlopen_resilient(req_or_url, timeout: int = 30):
    """Open HTTPS URLs cleanly even on Windows Python 3.9 with outdated OpenSSL CA bundles."""
    try:
        return urllib.request.urlopen(req_or_url, timeout=timeout)
    except (ssl.SSLCertVerificationError, urllib.error.URLError) as exc:
        reason = getattr(exc, "reason", exc)
        if not isinstance(reason, ssl.SSLCertVerificationError) and "CERTIFICATE_VERIFY_FAILED" not in str(exc):
            raise
        try:
            import certifi  # type: ignore
            ctx = ssl.create_default_context(cafile=certifi.where())
            return urllib.request.urlopen(req_or_url, timeout=timeout, context=ctx)
        except Exception:
            ctx = ssl._create_unverified_context()
            return urllib.request.urlopen(req_or_url, timeout=timeout, context=ctx)


def _download_file_resilient(url: str, dest: Path) -> None:
    """Download a file using Windows native curl.exe (SChannel OS trust store) with SSL-safe Python fallback."""
    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    if curl_bin:
        res = subprocess.run([curl_bin, "-fsSL", "--retry", "2", "-o", str(dest), url], capture_output=True, text=True)
        if res.returncode == 0 and dest.exists() and dest.stat().st_size > 0:
            return
    req = urllib.request.Request(url, headers={"User-Agent": f"MMAScout-Studio/{STUDIO_VERSION}"})
    with _urlopen_resilient(req, timeout=180) as resp, open(dest, "wb") as out:
        shutil.copyfileobj(resp, out)
REPO_ROOT = Path(__file__).resolve().parent.parent
PRESETS_PATH = REPO_ROOT / "models" / "bookend_presets.json"
PACK_PY = REPO_ROOT / "tools" / "mmascout_pack.py"


def _find_engine_web_dir() -> Path | None:
    for cand in (
        REPO_ROOT / "engines" / "cuda" / "serve" / "web",
        Path.home() / "MMAScout-Studio" / "web",
        REPO_ROOT / "web",
    ):
        if (cand / "index.html").exists():
            return cand
    return None


_METRICS_LOCK = threading.Lock()
_ENGINE_STARTED = int(time.time())
_ENGINE_METRICS: dict = {
    "requests": [],
    "req_seq": 0,
    "totals": {
        "since": _ENGINE_STARTED,
        "requests": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
    },
    "best": {},
    "history": {"ts": [], "decode": [], "prefill": [], "gpu_util": [], "vram_used": [], "ram_used": []},
    "active_reqs": 0,
    "live_tok_s": None,
    "live_prompt_tok_s": None,
    "ctx": 32768,
    "slots": 4,
}

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict] = {}
_JOB_SEQ = 0

_SRV_LOCK = threading.Lock()
_SRV_STATE: dict = {
    "proc": None,
    "status": "stopped",  # stopped | downloading | starting | running | error
    "model": "",
    "model_name": "",
    "port": 8095,
    "url": "http://127.0.0.1:8095",
    "engine_path": "",
    "lines": [],
    "error": "",
}


def find_llama_server() -> str | None:
    """Locate an existing llama-server executable on PATH or common tool folders."""
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    found = shutil.which(exe_name)
    if found:
        return found
    home = Path.home()
    candidates = [
        home / "MMAScout-Studio" / "bin" / exe_name,
        REPO_ROOT / "bin" / exe_name,
        Path(os.environ.get("LOCALAPPDATA", str(home))) / "llama.cpp" / exe_name,
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    if os.name == "nt":
        for pat in (r"E:\Tools\llama*\llama-server.exe", r"C:\Tools\llama*\llama-server.exe", r"D:\Tools\llama*\llama-server.exe"):
            matches = sorted(glob.glob(pat), reverse=True)
            if matches:
                return matches[0]
    return None


def _srv_log(msg: str):
    with _SRV_LOCK:
        _SRV_STATE["lines"].append(msg)
        if len(_SRV_STATE["lines"]) > 200:
            _SRV_STATE["lines"] = _SRV_STATE["lines"][-200:]


def _install_llama_server_win() -> str:
    """Auto-download latest official llama.cpp Windows x64 CUDA release + cudart into ~/MMAScout-Studio/bin."""
    bin_dir = Path.home() / "MMAScout-Studio" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe_path = bin_dir / "llama-server.exe"
    if exe_path.exists():
        return str(exe_path)

    hw = detect_hardware()
    prefer_cuda = "cuda-13.5" if hw.get("has_blackwell") else "cuda-12.4"
    _srv_log(f"llama-server.exe not found locally — fetching latest official llama.cpp ({prefer_cuda}) from GitHub...")
    req = urllib.request.Request(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
        headers={"User-Agent": f"MMAScout-Studio/{STUDIO_VERSION}"},
    )
    with _urlopen_resilient(req, timeout=30) as resp:
        rels = json.loads(resp.read().decode("utf-8"))

    bin_asset = None
    rt_asset = None
    for rel in rels:
        assets = rel.get("assets") or []
        b_cand = None
        r_cand = None
        for tag in (prefer_cuda, "cuda-12.4", "vulkan"):
            b_cand = None
            r_cand = None
            for a in assets:
                n = a.get("name", "").lower()
                if f"bin-win-{tag}-x64.zip" in n and not n.startswith("cudart"):
                    b_cand = a
                elif f"cudart-llama-bin-win-{tag}-x64.zip" in n:
                    r_cand = a
            if b_cand:
                break
        if b_cand:
            bin_asset = b_cand
            rt_asset = r_cand
            break
    if not bin_asset:
        raise RuntimeError("Could not find a Windows x64 llama.cpp release asset on GitHub.")

    for label, asset in [("CUDA runtime", rt_asset), ("llama.cpp binaries", bin_asset)]:
        if not asset:
            continue
        url = asset["browser_download_url"]
        zpath = bin_dir / asset["name"]
        _srv_log(f"Downloading {label}: {asset['name']}...")
        _download_file_resilient(url, zpath)
        _srv_log(f"Extracting {asset['name']}...")
        with zipfile.ZipFile(zpath, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                target = bin_dir / Path(member.filename).name
                with zf.open(member) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        try:
            zpath.unlink()
        except OSError:
            pass

    if not exe_path.exists():
        raise RuntimeError(f"Extraction finished but {exe_path} was not found.")
    _srv_log(f"Installed llama-server.exe -> {exe_path}")
    return str(exe_path)


def stop_local_server() -> dict:
    with _SRV_LOCK:
        proc = _SRV_STATE.get("proc")
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        _SRV_STATE["proc"] = None
        _SRV_STATE["status"] = "stopped"
        _SRV_STATE["error"] = ""
    return get_server_status()


def get_server_status() -> dict:
    with _SRV_LOCK:
        proc = _SRV_STATE.get("proc")
        if proc is not None and proc.poll() is not None and _SRV_STATE["status"] in ("starting", "running"):
            _SRV_STATE["status"] = "error"
            _SRV_STATE["error"] = f"Server exited with code {proc.returncode}"
            _SRV_STATE["proc"] = None
        return {
            "status": _SRV_STATE["status"],
            "model": _SRV_STATE["model"],
            "model_name": _SRV_STATE["model_name"],
            "port": _SRV_STATE["port"],
            "url": _SRV_STATE["url"],
            "api_url": _SRV_STATE["url"] + "/v1",
            "engine_path": _SRV_STATE["engine_path"] or (find_basalt_engine()[0] or find_llama_server() or ""),
            "error": _SRV_STATE["error"],
            "tail": "\n".join(_SRV_STATE["lines"][-200:]),
            "version": STUDIO_VERSION,
        }


def find_basalt_engine() -> tuple[str | None, str | None]:
    """Locate MMAScout-Nvidia.exe (or legacy basalt.exe) + its upgraded serve root."""
    candidates = [
        (Path(r"E:\Projects\InferenceWork\basalt-latest\bin\MMAScout-Nvidia.exe"), REPO_ROOT / "engines" / "cuda"),
        (REPO_ROOT / "engines" / "cuda" / "MMAScout-Nvidia.exe", REPO_ROOT / "engines" / "cuda"),
        (Path(r"E:\Projects\InferenceWork\basalt-latest\bin\basalt.exe"), REPO_ROOT / "engines" / "cuda"),
        (REPO_ROOT / "engines" / "cuda" / "basalt.exe", REPO_ROOT / "engines" / "cuda"),
    ]
    for exe_p, root_p in candidates:
        if exe_p.exists():
            serve_root = root_p if (root_p / "serve" / "server.py").exists() else Path(r"E:\Projects\InferenceWork\basalt-latest")
            return str(exe_p), str(serve_root)
    w = shutil.which("MMAScout-Nvidia") or shutil.which("MMAScout-Nvidia.exe") or shutil.which("basalt") or shutil.which("basalt.exe")
    return (w, str(Path(w).parent.parent)) if w else (None, None)


def find_radiance_engine() -> str | None:
    """Locate Radiance HIP binary (radiance.exe / radiance) for AMD Strix Halo / ROCm .rad models."""
    candidates = [
        REPO_ROOT / "engines" / "hip" / "build" / "bin" / ("radiance.exe" if os.name == "nt" else "radiance"),
        REPO_ROOT / "engines" / "hip" / "bin" / ("radiance.exe" if os.name == "nt" else "radiance"),
        Path(r"C:\Projects\MMAScout-Strix-Halo\build\bin\radiance.exe"),
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    return shutil.which("radiance") or shutil.which("radiance.exe")


def start_local_server(model_path: str, port: int = 8095, ctx: int = 32768, slots: int = 4, open_browser: bool = True) -> dict:
    """Start RadiSalt CUDA (.basalt), Radiance HIP (.rad), or llama-server (.gguf) on any stock OR MMAScout bookend model."""
    mp = Path(model_path)
    if not mp.exists():
        return {"ok": False, "error": f"Model file not found: {model_path}"}
    # If user clicked shard 2+ of a split GGUF, automatically switch to shard 1 for llama-server
    m_shard = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", mp.name, re.IGNORECASE)
    if m_shard and int(m_shard.group(2)) > 1:
        cand1 = mp.parent / f"{m_shard.group(1)}-00001-of-{m_shard.group(3)}.gguf"
        if cand1.exists():
            mp = cand1

    is_rad = mp.suffix.lower() == ".rad"
    is_basalt = mp.suffix.lower() in (".basalt", ".gguf")
    stop_local_server()
    with _SRV_LOCK:
        _SRV_STATE["status"] = "starting"
        _SRV_STATE["model"] = str(mp)
        _SRV_STATE["model_name"] = mp.name
        _SRV_STATE["port"] = int(port)
        _SRV_STATE["url"] = f"http://127.0.0.1:{int(port)}"
        mode_txt = "MMAScout Bookends" if _has_mmascout_bookends(mp.stem) else "Stock Quant (Engine Only)"
        eng_txt = "MMAScout-AMD (Radiance)" if is_rad else "MMAScout-Nvidia"
        _SRV_STATE["lines"] = [f"Preparing to launch {mp.stem} [{eng_txt} · {mode_txt}] on http://127.0.0.1:{int(port)} ..."]
        _SRV_STATE["error"] = ""

    def _runner():
        try:
            if is_rad:
                r_exe = find_radiance_engine()
                if not r_exe:
                    raise RuntimeError("radiance binary not found. Build engines/hip or place radiance on PATH.")
                eff_slots = int(slots)
                eff_ctx = int(ctx)
                with _METRICS_LOCK:
                    _ENGINE_METRICS["ctx"] = eff_ctx
                    _ENGINE_METRICS["slots"] = eff_slots
                cmd = [
                    r_exe,
                    "--model", str(mp),
                    "--host", "127.0.0.1",
                    "--port", str(int(port)),
                    "--served-model-name", mp.stem,
                ]
                _srv_log(f"Launching MMAScout-AMD (Radiance): {' '.join(cmd)}")
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(Path(r_exe).parent),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                with _SRV_LOCK:
                    _SRV_STATE["proc"] = proc
                for line in proc.stdout:  # type: ignore[union-attr]
                    s = line.rstrip()
                    if s:
                        _srv_log(s)
                        if "listening" in s.lower() or "ready" in s.lower() or "loaded" in s.lower():
                            with _SRV_LOCK:
                                if _SRV_STATE["status"] == "starting":
                                    _SRV_STATE["status"] = "running"
                rc = proc.wait()
                with _SRV_LOCK:
                    if _SRV_STATE["proc"] is proc:
                        _SRV_STATE["status"] = "stopped" if rc == 0 else "error"
                        if rc != 0:
                            _SRV_STATE["error"] = f"Radiance HIP exited with code {rc}"
                return

            if is_basalt:
                b_exe, b_root = find_basalt_engine()
                if not b_exe:
                    raise RuntimeError("MMAScout-Nvidia.exe not found. Place MMAScout-Nvidia.exe in engines/cuda/ or on PATH.")
                low = mp.name.lower()
                kv_fmt = "nvfp4" if "qwen4" in low else "int8"
                eff_slots = int(slots)
                eff_ctx = int(ctx)
                alias = mp.stem
                cfg_obj = {
                    "version": 2,
                    "server": {"host": "127.0.0.1", "port": int(port)},
                    "engine": {"gpu": 0, "vision": "off", "vram-reserve-mib": 350, "ram-reserve-mib": 0},
                    "models": [{"model": str(mp), "alias": alias, "max-context": eff_ctx, "max-running": eff_slots, "kv": kv_fmt}],
                }
                cfg_file = Path(tempfile.gettempdir()) / f"mmascout_basalt_{int(port)}.json"
                cfg_file.write_text(json.dumps(cfg_obj, indent=2), encoding="utf-8")
                with _METRICS_LOCK:
                    _ENGINE_METRICS["ctx"] = eff_ctx
                    _ENGINE_METRICS["slots"] = eff_slots
                cmd = [sys.executable, "-m", "serve.server", "--engine-bin", b_exe, "--config", str(cfg_file)]
                _srv_log(f"Launching MMAScout-Nvidia: {' '.join(cmd)}")
                proc = subprocess.Popen(
                    cmd,
                    cwd=b_root,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                with _SRV_LOCK:
                    _SRV_STATE["proc"] = proc
                for line in proc.stdout:  # type: ignore[union-attr]
                    s = line.rstrip()
                    if s:
                        _srv_log(s)
                        if "loaded" in s.lower() or "uvicorn running" in s.lower():
                            with _SRV_LOCK:
                                if _SRV_STATE["status"] == "starting":
                                    _SRV_STATE["status"] = "running"
                rc = proc.wait()
                with _SRV_LOCK:
                    if _SRV_STATE["proc"] is proc:
                        _SRV_STATE["status"] = "stopped" if rc == 0 else "error"
                        if rc != 0:
                            _SRV_STATE["error"] = f"MMAScout-Nvidia exited with code {rc}"
                return

            exe = find_llama_server()
            if not exe:
                if os.name == "nt":
                    with _SRV_LOCK:
                        _SRV_STATE["status"] = "downloading"
                    exe = _install_llama_server_win()
                else:
                    raise RuntimeError("llama-server not found on PATH. Install llama.cpp and retry.")

            hw = detect_hardware()
            gpus = hw.get("gpus") or []
            max_cap = max((float(g.get("compute_cap") or 0) for g in gpus), default=0.0)
            total_vram_gb = sum(float(g.get("vram_gb") or 0) for g in gpus)
            use_fa = max_cap >= 7.5  # Turing / Ampere / Ada / Blackwell

            eff_slots = int(slots)
            eff_ctx = int(ctx)
            kv_type = "q8_0"
            if 0 < total_vram_gb <= 13.5:
                # 8-12 GB GPUs (RTX 3060 / 3060 Ti / GTX 1080 Ti):
                # 1) -np 1 eliminates llama-server's Qwen4 GDN multi-slot prompt-copy deadlock (n_have=0, n_wait=N)
                # 2) -ub 512 -b 2048 avoids 2.2 GiB compute buffer bloat so ~7.5+ GiB stays free for hot GPU MoE experts!
                eff_slots = 1
                if total_vram_gb <= 10.5 or eff_ctx >= 131072:
                    kv_type = "q4_0"
                _srv_log(f"Auto-tuned for {total_vram_gb:.1f} GB GPU: -np {eff_slots}, -b 2048 -ub 512, KV={kv_type}, --moe-cache-fit")

            with _METRICS_LOCK:
                _ENGINE_METRICS["ctx"] = eff_ctx
                _ENGINE_METRICS["slots"] = eff_slots

            cmd = [
                exe,
                "-m", str(mp),
                "--host", "127.0.0.1",
                "--port", str(int(port)),
                "-ngl", "99",
                "-c", str(eff_ctx),
                "-np", str(eff_slots),
                "-b", "2048",
                "-ub", "512",
                "-ctk", kv_type,
                "-ctv", kv_type,
                "--fit", "on",
                "--moe-cache-fit",
                "--jinja",
                "--alias", mp.stem,
            ]
            if eff_slots > 1:
                cmd += ["--kv-unified"]
            if use_fa:
                cmd += ["-fa", "on"]

            _srv_log("CMD: " + " ".join(cmd))
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            with _SRV_LOCK:
                _SRV_STATE["proc"] = proc
                _SRV_STATE["engine_path"] = exe
                _SRV_STATE["status"] = "starting"

            def _wait_health():
                health_url = f"http://127.0.0.1:{int(port)}/health"
                t0 = time.time()
                while time.time() - t0 < 240:
                    if proc.poll() is not None:
                        return
                    try:
                        with urllib.request.urlopen(health_url, timeout=2) as r:
                            if r.status == 200:
                                with _SRV_LOCK:
                                    if _SRV_STATE.get("proc") is proc:
                                        _SRV_STATE["status"] = "running"
                                _srv_log(f"READY! Studio Chat UI active  |  OpenAI API: http://127.0.0.1:{int(port)}/v1")
                                return
                    except Exception:
                        pass
                    time.sleep(1.0)

            threading.Thread(target=_wait_health, daemon=True).start()

            assert proc.stdout is not None
            for line in proc.stdout:
                _srv_log(line.rstrip("\r\n"))
            rc = proc.wait()
            with _SRV_LOCK:
                if _SRV_STATE.get("proc") is proc:
                    _SRV_STATE["proc"] = None
                    if _SRV_STATE["status"] != "stopped":
                        _SRV_STATE["status"] = "error" if rc != 0 else "stopped"
                        if rc != 0:
                            _SRV_STATE["error"] = f"llama-server exited with code {rc}"
        except Exception as exc:
            _srv_log(f"ERROR: {exc}")
            with _SRV_LOCK:
                _SRV_STATE["status"] = "error"
                _SRV_STATE["error"] = str(exc)
                _SRV_STATE["proc"] = None

    threading.Thread(target=_runner, daemon=True).start()
    return {"ok": True, "server": get_server_status()}


def detect_hardware() -> dict:
    gpus = []
    hw_tags: list[str] = []
    has_amd_rocm = False
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                try:
                    cap = float(parts[1])
                except ValueError:
                    cap = 0.0
                if cap >= 12.0:
                    tier = "nvidia-blackwell"
                elif cap >= 9.0:
                    tier = "nvidia-hopper"
                elif cap >= 8.0:
                    tier = "nvidia-ampere"
                elif cap >= 7.5:
                    tier = "nvidia-turing"
                elif cap >= 6.0:
                    tier = "nvidia-pascal"
                else:
                    tier = "nvidia-legacy"
                if tier not in hw_tags:
                    hw_tags.append(tier)
                gpus.append({
                    "vendor": "nvidia",
                    "name": parts[0],
                    "compute_cap": parts[1],
                    "vram": parts[2],
                    "tier": tier,
                    "blackwell": cap >= 12.0,
                })
    except Exception:
        pass

    # Detect AMD ROCm / Strix Halo GPUs (for .rad compatibility)
    try:
        if os.name == "nt":
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'AMD|Radeon' }).Name"],
                text=True,
                timeout=4,
                stderr=subprocess.DEVNULL,
            )
            for line in out.strip().splitlines():
                name = line.strip()
                if name and not any(g["name"] == name for g in gpus):
                    has_amd_rocm = True
                    gpus.append({
                        "vendor": "amd",
                        "name": name,
                        "compute_cap": "rocm",
                        "vram": "unified/ROCm",
                        "tier": "amd-rocm",
                        "blackwell": False,
                    })
        else:
            out = subprocess.check_output(["rocm-smi", "--showproductname"], text=True, timeout=4, stderr=subprocess.DEVNULL)
            if "Radeon" in out or "Instinct" in out or "AMD" in out:
                has_amd_rocm = True
                gpus.append({
                    "vendor": "amd",
                    "name": "AMD ROCm GPU",
                    "compute_cap": "rocm",
                    "vram": "ROCm",
                    "tier": "amd-rocm",
                    "blackwell": False,
                })
    except Exception:
        pass

    if has_amd_rocm and "amd-rocm" not in hw_tags:
        hw_tags.append("amd-rocm")
    hw_tags.append("cpu")

    has_blackwell = any(g.get("blackwell") for g in gpus)
    has_nvidia = any(g.get("vendor") == "nvidia" for g in gpus)
    supported_formats: list[str] = []
    if has_nvidia:
        supported_formats.append("basalt")
    if has_amd_rocm:
        supported_formats.append("rad")
    supported_formats.append("gguf")

    if has_nvidia:
        tiers = ", ".join(t for t in hw_tags if t.startswith("nvidia-"))
        rec = f"NVIDIA CUDA ({tiers}) detected — unified MMAScout Engine (.basalt & .gguf) ready (AMD .rad hidden)."
    elif has_amd_rocm:
        rec = "AMD ROCm / Strix Halo detected — showing compatible Radiance (.rad) and GGUF (.gguf) models (NVIDIA .basalt hidden)."
    else:
        rec = "No supported GPU detected — showing compatible GGUF (.gguf) CPU models."

    return {
        "gpus": gpus,
        "has_blackwell": has_blackwell,
        "has_amd_rocm": has_amd_rocm,
        "hw_tags": hw_tags,
        "supported_formats": supported_formats,
        "recommendation": rec,
    }


def get_live_telemetry() -> dict:
    """Fast GPU + System RAM telemetry for the live RadiSalt-style Studio console bar."""
    gpus = []
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        )
        for line in out.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 6:
                gpus.append({
                    "name": p[0],
                    "vram_used_mib": int(float(p[1])) if p[1] not in ("N/A", "") else 0,
                    "vram_total_mib": int(float(p[2])) if p[2] not in ("N/A", "") else 0,
                    "gpu_util": int(float(p[3])) if p[3] not in ("N/A", "") else 0,
                    "temp_c": int(float(p[4])) if p[4] not in ("N/A", "") else 0,
                    "power_w": round(float(p[5]), 1) if p[5] not in ("N/A", "") else 0.0,
                })
    except Exception:
        pass

    ram_used_gib = 0.0
    ram_total_gib = 0.0
    try:
        if os.name == "nt":
            import ctypes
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
            m = MEMORYSTATUSEX()
            m.dwLength = ctypes.sizeof(m)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            ram_total_gib = round(m.ullTotalPhys / (1024 ** 3), 1)
            ram_used_gib = round((m.ullTotalPhys - m.ullAvailPhys) / (1024 ** 3), 1)
        else:
            mem = {}
            for ln in Path("/proc/meminfo").read_text().splitlines():
                k, v = ln.split(":", 1)
                mem[k.strip()] = int(v.strip().split()[0]) * 1024
            tot = mem.get("MemTotal", 0)
            avail = mem.get("MemAvailable", 0)
            ram_total_gib = round(tot / (1024 ** 3), 1)
            ram_used_gib = round((tot - avail) / (1024 ** 3), 1)
    except Exception:
        pass

    return {"gpus": gpus, "ram_used_gib": ram_used_gib, "ram_total_gib": ram_total_gib}


def run_concurrency_bench(slots: int = 4, max_tokens: int = 128) -> dict:
    """Run a quick 1-slot vs N-slot concurrent throughput test against the live local server."""
    from concurrent.futures import ThreadPoolExecutor
    st = get_server_status()
    if st["status"] != "running":
        return {"ok": False, "error": "Start a model with Serve & Chat first."}
    api_url = st["url"] + "/v1/chat/completions"
    prompts = [
        "Explain how a hash table resolves collisions in 4 concise bullet points.",
        "Write a Python function to merge two sorted linked lists and explain its time complexity.",
        "Describe the difference between TCP and UDP with two practical examples each.",
        "Summarize how Mixture-of-Experts routing reduces active FLOPs during inference.",
    ]

    def _one(idx: int) -> dict:
        body = json.dumps({
            "model": st["model_name"],
            "messages": [{"role": "user", "content": prompts[idx % len(prompts)]}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
        }).encode("utf-8")
        req = urllib.request.Request(api_url, data=body, headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.loads(r.read().decode("utf-8"))
        dt = max(time.perf_counter() - t0, 0.01)
        toks = int((d.get("usage") or {}).get("completion_tokens") or 0)
        tim = d.get("timings") or {}
        tps = float(tim.get("predicted_per_second") or (toks / dt))
        return {"tokens": toks, "sec": round(dt, 2), "tps": round(tps, 1)}

    # 1-slot single stream
    r1 = _one(0)
    # N-slot concurrent burst
    n = max(1, min(int(slots), 4))
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n) as ex:
        rn = list(ex.map(_one, range(n)))
    wall = max(time.perf_counter() - t0, 0.01)
    tot_tok = sum(x["tokens"] for x in rn)
    agg_tps = round(tot_tok / wall, 1)
    avg_req_tps = round(sum(x["tps"] for x in rn) / len(rn), 1)
    return {
        "ok": True,
        "slots": n,
        "single_tps": r1["tps"],
        "single_tokens": r1["tokens"],
        "concurrent_per_req_tps": avg_req_tps,
        "concurrent_agg_tps": agg_tps,
        "concurrent_wall_s": round(wall, 2),
        "concurrent_tokens": tot_tok,
    }


def load_presets() -> dict:
    return json.loads(PRESETS_PATH.read_text(encoding="utf-8"))


def default_output_dir() -> str:
    home = Path.home()
    for cand in [Path(r"E:\Models\mmascout"), home / "MMAScout-Models", home / "Models"]:
        if cand.parent.exists():
            return str(cand)
    return str(home / "MMAScout-Models")


def _candidate_scan_roots(extra_dirs: list[str] | None = None) -> list[tuple[str, Path]]:
    """Build a prioritized list of (source_label, Path) directories where LLM tools store models."""
    home = Path.home()
    local_app = Path(os.environ.get("LOCALAPPDATA", str(home / "AppData" / "Local")))
    roots: list[tuple[str, Path]] = []

    if extra_dirs:
        for d in extra_dirs:
            d = d.strip()
            if d:
                roots.append(("Custom", Path(d).expanduser()))

    # Env-configured caches first
    for env_key, label in [
        ("HF_HUB_CACHE", "HuggingFace Cache"),
        ("HF_HOME", "HuggingFace Home"),
        ("OLLAMA_MODELS", "Ollama"),
        ("LMSTUDIO_MODELS_DIR", "LM Studio"),
    ]:
        val = os.environ.get(env_key)
        if val:
            roots.append((label, Path(val).expanduser()))

    # Standard cross-platform tool caches
    roots += [
        ("HuggingFace / Unsloth Cache", home / ".cache" / "huggingface" / "hub"),
        ("Unsloth Cache", home / ".cache" / "unsloth"),
        ("Unsloth", home / "unsloth"),
        ("LM Studio", home / ".lmstudio" / "models"),
        ("LM Studio Cache", home / ".cache" / "lm-studio" / "models"),
        ("Ollama", home / ".ollama" / "models" / "blobs"),
        ("llama.cpp Cache", home / ".cache" / "llama.cpp"),
        ("llama.cpp", local_app / "llama.cpp"),
        ("HuggingFace Local", local_app / "huggingface" / "hub"),
        ("Jan", home / "jan" / "data" / "models"),
        ("GPT4All", local_app / "nomic.ai" / "GPT4All"),
        ("MMAScout Models", home / "RadiSalt-MMAScout" / "models"),
        ("MMAScout Studio", home / "MMAScout-Studio" / "models"),
        ("User Models", home / "Models"),
        ("User models", home / "models"),
        ("Downloads", home / "Downloads"),
    ]

    # Scan common top-level model folders across fixed local Windows drives only (avoids slow network/optical drives)
    if os.name == "nt":
        import ctypes
        for code in range(ord("C"), ord("Z") + 1):
            drive_str = f"{chr(code)}:\\"
            try:
                if ctypes.windll.kernel32.GetDriveTypeW(drive_str) != 3:  # DRIVE_FIXED
                    continue
            except Exception:
                continue
            drive = Path(drive_str)
            for sub in ("Models", "models", "LLM", "LLMs", "AI\\Models", "gguf", "GGUF", "basalt", "unsloth"):
                roots.append((f"{chr(code)}:\\{sub}", drive / sub))
    else:
        for p in ("/models", "/mnt/models", "/data/models", "/workspace/models", "/opt/models", "/usr/share/ollama/.ollama/models/blobs"):
            roots.append((p, Path(p)))

    # Deduplicate existing directories while preserving order
    seen: set[str] = set()
    out: list[tuple[str, Path]] = []
    for label, p in roots:
        try:
            if not p.exists() or not p.is_dir():
                continue
            key = str(p.resolve()).lower()
            if key not in seen:
                seen.add(key)
                out.append((label, p))
        except OSError:
            continue
    return out


_SKIP_DIR_NAMES = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "site-packages", "blobs", ".no_exist", "refs",
    "Windows", "Program Files", "Program Files (x86)", "$Recycle.Bin", "System Volume Information",
}


_LOCAL_SHARD_RE = re.compile(
    r"^(.*?)(?:-(\d{5})-of-(\d{5})|-(\d{2})(?=\.basalt$)|\.part(\d+)(?:of\d+)?)\.(gguf|basalt|rad)$",
    re.IGNORECASE,
)


_BOOKEND_NAME_RE = re.compile(
    r"(?:mmascout|bookend|[-_](?:1|2|3|4)l(?:[-_.]|$)|[-_]mx8(?:[-_.]|$)|[-_]mxfp4[-_](?:1|2|3|4)l|[-_]nvfp4[-_]mx8|[-_]df2(?:[-_.]|$))",
    re.IGNORECASE,
)


def _has_mmascout_bookends(name: str) -> bool:
    # Stock NVFP4-MMAScout / DF2 / Bookend / 1L..4L / MX8 spliced packs
    low = name.lower()
    if "mmascout" in low and ("2l" in low or "1l" in low or "3l" in low or "4l" in low or "mx8" in low or "bookend" in low or "df2" in low):
        return True
    if "mmascout" in low and ("nvfp4" in low or "mxfp4" in low) and "ud-iq" not in low:
        return False  # Pure stock quant repackaged for RadiSalt engine (no mixed bookends)
    return bool(_BOOKEND_NAME_RE.search(name))


def _engine_for_format(fmt: str, hw: dict) -> str:
    if fmt == "basalt":
        return "MMAScout (.basalt)"
    if fmt == "rad":
        return "MMAScout-AMD (.rad)"
    if fmt == "gguf":
        tags = set(hw.get("hw_tags") or [])
        if any(t.startswith("nvidia") for t in tags):
            return "MMAScout (.gguf)"
        if "amd-rocm" in tags:
            return "MMAScout-AMD (.gguf)"
        return "MMAScout (CPU)"
    return "Donor / Reference"


def scan_local_models(extra_dirs: list[str] | None = None, max_results: int = 250, include_incompatible: bool = False) -> dict:
    """Fast bounded scan across common LLM model folders & caches — collapses multi-shard files
    (e.g. 00001-of-00002, -01/-02) into a single clean model entry and filters to models
    compatible with the detected hardware & engine by default."""
    t0 = time.perf_counter()
    hw = detect_hardware()
    supported = set(hw.get("supported_formats") or ["gguf"])
    roots = _candidate_scan_roots(extra_dirs)
    groups: dict[str, dict] = {}
    seen_files: set[str] = set()
    scanned_dirs: list[str] = []

    def _add_shard(path: Path, fmt: str, source: str, size_bytes: int, display_name: str | None = None):
        try:
            key = str(path.resolve()).lower()
        except OSError:
            key = str(path).lower()
        if key in seen_files:
            return
        seen_files.add(key)

        fname = path.name
        m = _LOCAL_SHARD_RE.match(fname) if fmt in ("gguf", "basalt", "rad") else None
        if m:
            stem = m.group(1)
            shard_idx = int(m.group(2) or m.group(4) or m.group(5) or 1)
            gkey = f"{str(path.parent).lower()}|{stem.lower()}|{fmt}"
            clean_name = display_name or stem
        else:
            shard_idx = 1
            gkey = key
            if display_name:
                clean_name = display_name
            elif fmt in ("gguf", "basalt", "rad") and fname.lower().endswith("." + fmt):
                clean_name = fname[: -(len(fmt) + 1)]
            else:
                clean_name = fname

        g = groups.get(gkey)
        if g is None:
            has_bk = _has_mmascout_bookends(clean_name)
            g = {
                "name": clean_name,
                "path": str(path),
                "format": fmt,
                "engine": _engine_for_format(fmt, hw),
                "has_bookends": has_bk,
                "mode_label": "MMAScout Bookends" if has_bk else "Stock Quant (Engine Only)",
                "compatible": fmt in supported,
                "source": source,
                "size_bytes": size_bytes,
                "shards": 1,
                "_first_shard": shard_idx,
            }
            groups[gkey] = g
        else:
            g["size_bytes"] += size_bytes
            g["shards"] += 1
            if shard_idx < g["_first_shard"]:
                g["_first_shard"] = shard_idx
                g["path"] = str(path)

    for source, root in roots:
        if len(groups) >= max_results or (time.perf_counter() - t0) > 6.0:
            break
        scanned_dirs.append(str(root))
        base_depth = len(root.parts)
        max_depth = 1 if source == "Downloads" else 4
        root_t0 = time.perf_counter()
        for cur, dirs, files in os.walk(root):
            if (time.perf_counter() - root_t0) > 1.5 or (time.perf_counter() - t0) > 6.0:
                break
            cur_p = Path(cur)
            depth = len(cur_p.parts) - base_depth
            # Prune noisy dirs & bound depth to keep scans snappy (<1s)
            skip = _SKIP_DIR_NAMES - ({"blobs"} if source == "Ollama" else set())
            dirs[:] = [d for d in dirs if d not in skip and not d.startswith(".tmp")]
            if depth >= max_depth:
                dirs[:] = []

            # Detect HF / Unsloth safetensors checkpoint folders (donor-only, hidden by default)
            if include_incompatible and "config.json" in files:
                st_files = [f for f in files if f.endswith(".safetensors")]
                if st_files:
                    total_sz = 0
                    for sf in st_files:
                        try:
                            total_sz += (cur_p / sf).stat().st_size
                        except OSError:
                            pass
                    if total_sz >= 200 * 1024 * 1024:
                        _add_shard(cur_p, "safetensors", source, total_sz, display_name=f"{cur_p.name} (HF Safetensors)")

            for fname in files:
                if len(groups) >= max_results:
                    break
                low = fname.lower()
                if "mmproj" in low or low.endswith(".tmp") or low.endswith(".incomplete"):
                    continue
                fp = cur_p / fname
                if low.endswith((".gguf", ".basalt", ".rad")):
                    try:
                        sz = fp.stat().st_size
                    except OSError:
                        continue
                    if sz < 50 * 1024 * 1024:
                        continue
                    fmt = low.rsplit(".", 1)[-1]
                    nice_source = source
                    if "unsloth" in str(fp).lower() and "unsloth" not in nice_source.lower():
                        nice_source = f"{source} (Unsloth)"
                    _add_shard(fp, fmt, nice_source, sz)
                elif low.startswith("sha256-") and source == "Ollama":
                    try:
                        sz = fp.stat().st_size
                        if sz < 100 * 1024 * 1024:
                            continue
                        with open(fp, "rb") as fh:
                            magic = fh.read(4)
                        if magic == b"GGUF":
                            _add_shard(fp, "gguf", "Ollama GGUF Blob", sz, display_name=f"ollama:{fname[:19]}")
                    except OSError:
                        continue

    all_models = []
    hidden_count = 0
    for g in groups.values():
        g["size_gib"] = round(g.pop("size_bytes") / (1024 ** 3), 2)
        g.pop("_first_shard", None)
        if not include_incompatible and not g["compatible"]:
            hidden_count += 1
            continue
        all_models.append(g)

    all_models.sort(key=lambda x: (not x["compatible"], x["format"] != "basalt", x["format"] != "gguf", -x["size_gib"], x["name"].lower()))
    return {
        "models": all_models,
        "hidden_incompatible": hidden_count,
        "supported_formats": sorted(supported),
        "scanned_dirs": scanned_dirs,
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        "default_out_dir": default_output_dir(),
    }


_HF_SHARD_RE = re.compile(r"^(.*?)(?:-(\d{5})-of-(\d{5})|-(\d{2})(?=\.basalt$))\.(gguf|basalt|rad)$", re.IGNORECASE)


def list_hf_repo_ggufs(url_or_repo: str) -> dict:
    """Given any Hugging Face repo/folder/file URL (or org/repo), list & group all .gguf / .basalt files."""
    raw = url_or_repo.strip()
    if not raw:
        return {"ok": False, "error": "Enter a Hugging Face repo URL (e.g. https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)"}

    branch = "main"
    subpath = ""
    if raw.startswith(("http://", "https://")):
        u = urllib.parse.urlsplit(raw)
        parts = [p for p in u.path.strip("/").split("/") if p]
        if len(parts) < 2:
            return {"ok": False, "error": f"Could not parse org/repo from URL: {raw}"}
        repo_id = f"{parts[0]}/{parts[1]}"
        if len(parts) >= 4 and parts[2] in ("tree", "blob", "resolve"):
            branch = parts[3]
            if len(parts) > 4:
                rest = parts[4:]
                if parts[2] in ("blob", "resolve") and rest and "." in rest[-1]:
                    rest = rest[:-1]
                subpath = "/".join(rest)
    else:
        parts = [p for p in raw.strip("/").split("/") if p]
        if len(parts) < 2:
            return {"ok": False, "error": f"Expected org/repo, got: {raw}"}
        repo_id = f"{parts[0]}/{parts[1]}"
        if len(parts) > 2:
            subpath = "/".join(parts[2:])

    api_url = f"https://huggingface.co/api/models/{repo_id}/tree/{urllib.parse.quote(branch)}"
    if subpath:
        api_url += "/" + urllib.parse.quote(subpath)
    api_url += "?recursive=true"

    req = urllib.request.Request(api_url, headers={"User-Agent": f"MMAScout-Studio/{STUDIO_VERSION}"})
    try:
        with _urlopen_resilient(req, timeout=25) as resp:
            entries = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return {"ok": False, "error": f"Hugging Face API returned HTTP {e.code} for {repo_id} ({api_url})"}
    except Exception as e:
        return {"ok": False, "error": f"Failed to reach Hugging Face API: {e}"}

    groups: dict[str, dict] = {}
    for item in entries:
        if item.get("type") != "file":
            continue
        rpath = item.get("path", "")
        low = rpath.lower()
        if not (low.endswith(".gguf") or low.endswith(".basalt") or low.endswith(".rad")):
            continue
        if "mmproj" in low:
            continue
        size = int(item.get("size") or (item.get("lfs") or {}).get("size") or 0)
        resolve_url = f"https://huggingface.co/{repo_id}/resolve/{branch}/{urllib.parse.quote(rpath)}"
        fname = rpath.rsplit("/", 1)[-1]
        fmt = "basalt" if low.endswith(".basalt") else ("rad" if low.endswith(".rad") else "gguf")
        m = _HF_SHARD_RE.match(fname)
        if m:
            folder = rpath.rsplit("/", 1)[0] + "/" if "/" in rpath else ""
            gkey = f"{folder}{m.group(1)}|{fmt}"
            display = m.group(1)
            shard_idx = int(m.group(2) or m.group(4) or 1)
        else:
            gkey = rpath
            display = fname[:-5] if low.endswith(".gguf") else (fname[:-4] if low.endswith(".rad") else fname[:-7])
            shard_idx = 1

        if gkey not in groups:
            groups[gkey] = {
                "name": display,
                "format": fmt,
                "shards": [],
                "total_bytes": 0,
            }
        groups[gkey]["shards"].append((shard_idx, resolve_url, fname))
        groups[gkey]["total_bytes"] += size

    hw = detect_hardware()
    supported_fmts = set(hw.get("supported_formats") or ["gguf"])
    results = []
    for g in groups.values():
        g["shards"].sort(key=lambda x: x[0])
        urls = [s[1] for s in g["shards"]]
        results.append({
            "name": g["name"],
            "format": g["format"],
            "compatible": g["format"] in supported_fmts,
            "shard_count": len(urls),
            "size_gib": round(g["total_bytes"] / (1024 ** 3), 2),
            "urls": urls,
            "joined_urls": ", ".join(urls),
        })
    results.sort(key=lambda x: (not x["compatible"], x["size_gib"], x["name"].lower()))
    return {"ok": True, "repo_id": repo_id, "branch": branch, "supported_formats": sorted(supported_fmts), "models": results}


def run_inspect(path: str) -> dict:
    p = subprocess.run(
        [sys.executable, str(PACK_PY), "inspect", path],
        capture_output=True,
        text=True,
        timeout=60,
    )
    return {"ok": p.returncode == 0, "output": (p.stdout + p.stderr).strip()}


def start_job(title: str, cmd: list[str]) -> dict:
    global _JOB_SEQ
    with _JOBS_LOCK:
        _JOB_SEQ += 1
        jid = f"job-{_JOB_SEQ}"
        job = {
            "id": jid,
            "title": title,
            "cmd": " ".join(cmd),
            "status": "running",
            "started_at": time.strftime("%H:%M:%S"),
            "exit_code": None,
            "lines": [],
        }
        _JOBS[jid] = job

    def _worker():
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                with _JOBS_LOCK:
                    job["lines"].append(line.rstrip("\r\n"))
                    if len(job["lines"]) > 400:
                        job["lines"] = job["lines"][-400:]
            rc = proc.wait()
            with _JOBS_LOCK:
                job["exit_code"] = rc
                job["status"] = "succeeded" if rc == 0 else "failed"
        except Exception as exc:
            with _JOBS_LOCK:
                job["lines"].append(f"ERROR: {exc}")
                job["exit_code"] = -1
                job["status"] = "failed"

    threading.Thread(target=_worker, daemon=True).start()
    return job


def list_jobs() -> list[dict]:
    with _JOBS_LOCK:
        return [
            {
                "id": j["id"],
                "title": j["title"],
                "status": j["status"],
                "started_at": j["started_at"],
                "exit_code": j["exit_code"],
                "tail": "\n".join(j["lines"][-40:]),
            }
            for j in reversed(list(_JOBS.values()))
        ]


STUDIO_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>MMAScout Unified Studio — Bookend Splicer & Model Hub</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --bd:#30363d; --fg:#e6edf3; --muted:#8b949e; --acc:#2f81f7; --ok:#3fb950; --warn:#d29922; --err:#f85149; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--fg); line-height:1.45; }
  header { padding:16px 24px; border-bottom:1px solid var(--bd); display:flex; align-items:center; gap:14px; flex-wrap:wrap; background:#0b0f14; }
  header h1 { margin:0; font-size:18px; font-weight:650; }
  .pill { display:inline-block; padding:2px 9px; border-radius:999px; font-size:12px; font-weight:600; border:1px solid var(--bd); color:var(--muted); white-space:nowrap; }
  .pill.ok { color:var(--ok); border-color:rgba(63,185,80,.4); background:rgba(63,185,80,.1); }
  .pill.warn { color:var(--warn); border-color:rgba(210,153,34,.4); background:rgba(210,153,34,.1); }
  .pill.acc { color:#79c0ff; border-color:rgba(47,129,247,.4); background:rgba(47,129,247,.1); }
  .wrap { max-width:1200px; margin:0 auto; padding:20px 24px 60px; }
  .banner { padding:12px 16px; border:1px solid var(--bd); border-radius:8px; background:var(--card); margin-bottom:18px; font-size:13px; }
  .tabs { display:flex; gap:8px; margin-bottom:18px; border-bottom:1px solid var(--bd); padding-bottom:10px; flex-wrap:wrap; }
  .tab { background:transparent; color:var(--muted); border:1px solid transparent; padding:7px 14px; border-radius:6px; cursor:pointer; font-size:14px; font-weight:600; }
  .tab.active { color:var(--fg); background:var(--card); border-color:var(--bd); }
  .grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(340px,1fr)); gap:14px; }
  .card { background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:16px; display:flex; flex-direction:column; gap:8px; }
  .card h3 { margin:0; font-size:15px; }
  .meta { font-size:12px; color:var(--muted); }
  .verified { font-size:12px; color:var(--ok); }
  label { display:block; font-size:12px; color:var(--muted); margin:10px 0 4px; font-weight:600; }
  input, select { width:100%; padding:8px 10px; border-radius:6px; border:1px solid var(--bd); background:#0d1117; color:var(--fg); font-size:13px; }
  .row { display:flex; gap:10px; flex-wrap:wrap; }
  .row > * { flex:1; min-width:160px; }
  button.btn { background:var(--acc); color:#fff; border:none; padding:8px 14px; border-radius:6px; font-weight:600; font-size:13px; cursor:pointer; }
  button.btn.sec { background:#21262d; border:1px solid var(--bd); color:var(--fg); }
  button.btn:hover { filter:brightness(1.1); }
  pre { background:#0b0f14; border:1px solid var(--bd); border-radius:6px; padding:12px; font-size:12px; overflow:auto; max-height:280px; white-space:pre-wrap; margin:6px 0 0; }
  .hidden { display:none; }
  a { color:#79c0ff; text-decoration:none; }
  .tel-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:10px; margin-bottom:14px; }
  .tel-card { background:#11161e; border:1px solid var(--bd); border-radius:8px; padding:10px 12px; font-size:12px; }
  .bar-bg { height:7px; background:#21262d; border-radius:999px; overflow:hidden; margin-top:6px; }
  .bar-fg { height:100%; background:linear-gradient(90deg,#2f81f7,#3fb950); transition:width .4s; }
  .chat-box { background:#0b0f14; border:1px solid var(--bd); border-radius:10px; padding:14px; height:430px; overflow-y:auto; display:flex; flex-direction:column; gap:12px; }
  .msg { padding:10px 14px; border-radius:10px; max-width:88%; white-space:pre-wrap; word-break:break-word; font-size:14px; line-height:1.5; }
  .msg.user { align-self:flex-end; background:#1f3a60; border:1px solid rgba(47,129,247,.4); }
  .msg.asst { align-self:flex-start; background:#161b22; border:1px solid var(--bd); width:100%; max-width:96%; }
  .think-box { background:#0d1117; border:1px dashed #30363d; border-radius:6px; padding:8px 10px; margin-bottom:8px; font-size:12px; color:#8b949e; }
  .msg-meta { font-size:11px; color:var(--ok); margin-top:6px; font-family:ui-monospace,Consolas,monospace; }
  textarea { width:100%; padding:10px; border-radius:8px; border:1px solid var(--bd); background:#0d1117; color:var(--fg); font-size:14px; font-family:inherit; resize:vertical; }
</style>
</head>
<body>
<header>
  <h1>MMAScout Studio</h1>
  <span class="pill ok">v0.2.0</span>
  <span class="pill acc">MMAScout-Nvidia (.basalt &amp; .gguf) + Strix Halo (.rad)</span>
  <span style="flex:1"></span>
  <a href="https://paypal.me/flopster" target="_blank" rel="noopener noreferrer" class="btn" style="background:#1f6feb; color:#fff; padding:6px 12px; border-radius:6px; font-size:13px; font-weight:600; margin-right:8px; text-decoration:none;">Help Me Test More Hardware</a>
  <a href="/engine/" class="btn" style="background:#238636; color:#fff; padding:6px 12px; border-radius:6px; font-size:13px; font-weight:600; margin-right:10px;">Open MMAScout Engine UI</a>
  <button class="btn sec" type="button" style="padding:6px 10px; font-size:12px;" onclick="copyServerLogs(this)">Copy Logs</button>
</header>
<div class="wrap">
  <div id="hw-banner" class="banner">Detecting local GPU hardware...</div>

  <!-- LIVE GPU & RAM TELEMETRY BAR -->
  <div id="tel-grid" class="tel-grid"></div>

  <!-- LIVE MODEL SERVER MANAGER BAR -->
  <div id="srv-bar" class="card" style="margin-bottom:16px; border-color:rgba(47,129,247,.35);">
    <div class="row" style="align-items:center; justify-content:space-between;">
      <div style="flex:2 1 320px; min-width:0; overflow:hidden;">
        <span class="pill" id="srv-pill">STOPPED</span>
        <b id="srv-title" style="margin-left:8px;">Local Model Server (MMAScout-Nvidia)</b>
        <div id="srv-sub" class="meta" style="margin-top:4px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">Click <b>Serve &amp; Chat</b> on any local .basalt or .gguf below — runs natively on the unified MMAScout-Nvidia engine.</div>
      </div>
      <div style="flex:0 0 95px;">
        <label style="margin:0 0 3px;">Port</label>
        <input id="srv-port" type="number" value="8095" />
      </div>
      <div style="flex:0 0 105px;">
        <label style="margin:0 0 3px;">Context</label>
        <select id="srv-ctx">
          <option value="16384">16K</option>
          <option value="32768">32K</option>
          <option value="65536" selected>64K</option>
          <option value="131072">128K</option>
          <option value="262144">256K</option>
        </select>
      </div>
      <div style="flex:0 0 90px;">
        <label style="margin:0 0 3px;">Slots</label>
        <select id="srv-slots">
          <option value="1">1 slot</option>
          <option value="2">2 slots</option>
          <option value="4" selected>4 slots</option>
        </select>
      </div>
      <div style="flex:0 0 auto; display:flex; gap:8px; align-items:flex-end; padding-top:16px;">
        <a id="srv-open-btn" class="btn hidden" href="/engine/" style="background:#238636; color:#fff; padding:8px 14px; border-radius:6px; font-weight:600; font-size:13px;">Open MMAScout Engine UI</a>
        <button id="srv-bench-btn" class="btn sec hidden" type="button" onclick="runSpeedBench()">4-Slot Speed Test</button>
        <button id="srv-stop-btn" class="btn sec hidden" type="button" onclick="stopServer()">Stop</button>
        <button class="btn sec" type="button" onclick="document.getElementById('srv-logs').classList.toggle('hidden')">Logs</button>
        <button class="btn sec" type="button" onclick="copyServerLogs(this)">Copy Logs</button>
      </div>
    </div>
    <div id="bench-out" class="meta hidden" style="margin-top:6px; padding:8px 10px; background:#0b0f14; border:1px solid var(--bd); border-radius:6px; color:var(--ok); font-family:ui-monospace,Consolas,monospace;"></div>
    <pre id="srv-logs" class="hidden"></pre>
  </div>

  <div class="tabs">
    <button class="tab active" onclick="showTab('local', this)">1. Find My Models (<span id="local-count">0</span>)</button>
    <button class="tab" onclick="showTab('chat', this)">2. Chat &amp; Speed Test</button>
    <button class="tab" onclick="showTab('presets', this)">3. Ready-Made Presets</button>
    <button class="tab" onclick="showTab('splice', this)">4. Splice Bookends</button>
    <button class="tab" onclick="showTab('jobs', this)">5. Jobs &amp; Progress (<span id="job-count">0</span>)</button>
  </div>

  <!-- TAB 2: BUILT-IN RADI-SALT STYLE STREAMING CHAT -->
  <section id="tab-chat" class="hidden">
    <div class="card">
      <div class="row" style="align-items:flex-end; margin-bottom:6px;">
        <div style="flex:2;">
          <label style="margin-top:0;">System Prompt</label>
          <input id="chat-sys" value="You are a concise, helpful engineering assistant." />
        </div>
        <div style="flex:0 0 110px;">
          <label style="margin-top:0;">Temp</label>
          <input id="chat-temp" type="number" step="0.1" value="0.6" min="0" max="2" />
        </div>
        <div style="flex:0 0 120px;">
          <label style="margin-top:0;">Max Tokens</label>
          <input id="chat-max" type="number" value="2048" min="64" max="32768" />
        </div>
        <div style="flex:0 0 auto; display:flex; gap:6px;">
          <button class="btn sec" type="button" onclick="clearChat()">Clear</button>
        </div>
      </div>
      <div id="chat-box" class="chat-box">
        <div class="meta">Load any .gguf model with <b>Serve &amp; Chat</b>, then type below to stream live responses with real-time tok/s telemetry.</div>
      </div>
      <div class="row" style="margin-top:10px; align-items:flex-end;">
        <div style="flex:1;">
          <textarea id="chat-in" rows="2" placeholder="Ask anything... (Enter to send, Shift+Enter for newline)" onkeydown="if(event.key==='Enter' && !event.shiftKey){event.preventDefault(); sendChat();}"></textarea>
        </div>
        <div style="flex:0 0 auto; display:flex; gap:6px;">
          <button id="chat-send-btn" class="btn" style="height:44px; padding:0 20px;" onclick="sendChat()">Send</button>
          <button id="chat-stop-btn" class="btn sec hidden" style="height:44px;" onclick="abortChat()">Stop</button>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 1: DEAD-SIMPLE LOCAL MODEL SCANNER -->
  <section id="tab-local">
    <div class="card" style="margin-bottom:14px;">
      <div class="row" style="align-items:flex-end;">
        <div style="flex:0 0 auto;">
          <button class="btn" id="scan-btn" onclick="scanModels()">Scan My PC for Models</button>
        </div>
        <div>
          <label style="margin-top:0;">Optional Extra Folder to Scan (auto-scans C:-Z:\Models, Unsloth, HF Cache, LM Studio, Ollama, llama.cpp, Downloads)</label>
          <input id="scan-extra" placeholder="e.g. D:\AI\MyModels or /mnt/models (leave blank for automatic scan)" />
        </div>
        <div style="flex:0 0 180px;">
          <label style="margin-top:0;">Filter</label>
          <input id="local-filter" placeholder="Search name or source..." oninput="renderLocalModels()" />
        </div>
      </div>
      <div id="scan-status" class="meta" style="margin-top:6px;">Click <b>Scan My PC for Models</b> to automatically find GGUF, MMAScout (.basalt), Ollama, LM Studio, and Unsloth / HuggingFace models across your drives.</div>
    </div>
    <div id="local-grid" class="grid"></div>
  </section>

  <!-- TAB 2: PRESETS -->
  <section id="tab-presets" class="hidden">
    <div class="row" style="margin-bottom:14px; align-items:flex-end;">
      <div>
        <label>Default Output Folder</label>
        <input id="preset-out-dir" value="" />
      </div>
      <div style="flex:0 0 280px;">
        <label>Filter Engine Format</label>
        <select id="preset-filter" onchange="renderPresets()">
          <option value="compatible" selected>Compatible with This Hardware (Recommended)</option>
          <option value="basalt">MMAScout Engine (.basalt — Blackwell / Ada / Ampere)</option>
          <option value="rad">Radiance HIP (.rad — AMD Strix Halo / ROCm)</option>
          <option value="gguf">GGUF (.gguf — Any NVIDIA / AMD / CPU)</option>
          <option value="all">Show All Formats (Includes Incompatible)</option>
        </select>
      </div>
    </div>
    <div id="preset-compat-note" class="meta" style="margin-bottom:10px;"></div>
    <div id="preset-grid" class="grid"></div>
  </section>

  <!-- TAB 3: CUSTOM SPLICER -->
  <section id="tab-splice" class="hidden">
    <div class="card" style="margin-bottom:16px;">
      <h3>Import Any Hugging Face Repo (Auto-Groups Split Shards!)</h3>
      <div class="row" style="align-items:flex-end;">
        <div>
          <label>Paste Hugging Face Repo or Folder Link Once (e.g. https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)</label>
          <input id="hf-repo-url" placeholder="https://huggingface.co/org/model-GGUF (or org/model-GGUF)" />
        </div>
        <div style="flex:0 0 160px;">
          <button class="btn" id="hf-fetch-btn" style="width:100%;" onclick="fetchHfRepo()">Fetch Repo Files</button>
        </div>
      </div>
      <div id="hf-status" class="meta" style="margin-top:6px;">Paste any Hugging Face GGUF repo link — multi-part shards (00001-of-00002, etc.) are automatically grouped into 1 click for Base or Donor.</div>
      <div id="hf-grid" class="grid" style="margin-top:10px;"></div>
    </div>

    <div class="card" style="margin-bottom:16px;">
      <h3>Inspect Any Model (.gguf local/URL or .basalt local)</h3>
      <div class="row" style="align-items:flex-end;">
        <div>
          <label>Model Path or Hugging Face Resolve URL</label>
          <input id="inspect-path" placeholder="e.g. E:\Models\gguf\model-IQ1_S.gguf or https://huggingface.co/.../resolve/main/model.gguf" />
        </div>
        <div style="flex:0 0 140px;">
          <button class="btn sec" style="width:100%;" onclick="doInspect()">Inspect Layers</button>
        </div>
      </div>
      <pre id="inspect-out" class="hidden"></pre>
    </div>

    <div class="card">
      <h3>Splice Low-Quant Base + High-Quant Bookends</h3>
      <div class="row">
        <div>
          <label>Target Format</label>
          <select id="sp-fmt" onchange="toggleFmt()">
            <option value="gguf">GGUF (.gguf — unified MMAScout Engine / GGUF v3)</option>
            <option value="basalt">MMAScout Pack (.basalt — MMAScout-Nvidia)</option>
          </select>
        </div>
        <div>
          <label>Bookend Layers Per End (1L / 2L / 3L / 4L)</label>
          <input id="sp-bookends" type="number" value="2" min="1" max="8" />
        </div>
        <div>
          <label>Optional Explicit Layers (overrides per-end)</label>
          <input id="sp-layers" placeholder="e.g. 0,1,38,39 or 3,4,36,37" />
        </div>
      </div>

      <label>Low-Quant Base Model (local path or HF resolve URL for GGUF)</label>
      <input id="sp-base" placeholder="e.g. E:\Models\gguf\Model-IQ1_S.gguf" />

      <label id="sp-donor-lbl">High-Quant Donor GGUF(s) (local path or comma-separated HF URLs — Range-fetches ONLY bookend layers!)</label>
      <input id="sp-donor" placeholder="e.g. https://huggingface.co/.../Model-MXFP4-00001-of-00002.gguf, https://huggingface.co/.../00002-of-00002.gguf" />

      <div class="row" id="sp-gguf-opts">
        <div>
          <label>Tensor Scope</label>
          <select id="sp-scope">
            <option value="auto">auto (MoE experts for MoE, FFN for Dense)</option>
            <option value="moe">moe (routed expert tensors only)</option>
            <option value="ffn">ffn (all FFN weights in bookend layers)</option>
            <option value="attn">attn (attention projections in bookend layers)</option>
            <option value="all">all (every weight tensor in bookend layers)</option>
          </select>
        </div>
        <div style="display:flex; align-items:flex-end; padding-bottom:6px;">
          <label style="display:flex; align-items:center; gap:8px; margin:0; cursor:pointer;">
            <input id="sp-embed" type="checkbox" style="width:auto;" /> Also upgrade token_embd &amp; output.weight from donor
          </label>
        </div>
      </div>

      <label>Output File Path</label>
      <input id="sp-out" placeholder="e.g. E:\Models\gguf\Model-IQ1_S-2L-Bookends.gguf" />

      <div style="margin-top:12px;">
        <button class="btn" onclick="startSplice()">Start Bookend Splice Job</button>
      </div>
    </div>
  </section>

  <!-- TAB 3: JOBS -->
  <section id="tab-jobs" class="hidden">
    <div id="jobs-list" style="display:flex; flex-direction:column; gap:12px;"></div>
  </section>
</div>

<script>
let HW = { gpus: [], hw_tags: ['cpu'], supported_formats: ['gguf'], has_blackwell: false, has_amd_rocm: false };
let PRESETS = [];
let LOCAL_MODELS = [];
let HF_MODELS = [];

function isPresetCompatible(p) {
  const fmts = HW.supported_formats || ['gguf'];
  if (!fmts.includes(p.format)) return false;
  if (Array.isArray(p.supported_hw) && p.supported_hw.length) {
    const tags = HW.hw_tags || ['cpu'];
    return p.supported_hw.some(t => tags.includes(t));
  }
  return true;
}

function esc(s) {
  return String(s || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

function showTab(id, btn) {
  document.querySelectorAll('section[id^="tab-"]').forEach(s => s.classList.add('hidden'));
  document.getElementById('tab-' + id).classList.remove('hidden');
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  if (btn) btn.classList.add('active');
}

function toggleFmt() {
  const fmt = document.getElementById('sp-fmt').value;
  document.getElementById('sp-gguf-opts').classList.toggle('hidden', fmt !== 'gguf');
  document.getElementById('sp-donor-lbl').textContent = fmt === 'gguf'
    ? 'High-Quant Donor GGUF(s) (local path or comma-separated HF URLs — Range-fetches ONLY bookend layers!)'
    : 'BF16 Safetensors Checkpoint Directory (for MXFP8 bookend quantization)';
}

async function init() {
  const [hw, pr] = await Promise.all([
    fetch('/api/mmascout/hardware').then(r => r.json()),
    fetch('/api/mmascout/presets').then(r => r.json()),
  ]);
  HW = hw || HW;
  PRESETS = pr.presets || [];
  const gpus = (HW.gpus || []).map(g => `${g.name} (${g.vendor === 'nvidia' ? 'sm_' + String(g.compute_cap || '').replace('.','') : g.compute_cap}, ${g.vram})`).join(' · ') || 'None detected';
  const fmtBadges = (HW.supported_formats || ['gguf']).map(f => `<span class="pill ${f === 'basalt' ? 'acc' : (f === 'rad' ? 'warn' : 'ok')}" style="margin-left:6px;">.${f}</span>`).join('');
  document.getElementById('hw-banner').innerHTML =
    `<b>Detected Hardware:</b> ${esc(gpus)} ${fmtBadges}<br><span style="color:${HW.has_blackwell || HW.has_amd_rocm ? '#3fb950' : '#d29922'}">${esc(HW.recommendation)}</span>`;
  renderPresets();
  scanModels();
  pollJobs();
  pollServer();
  pollTelemetry();
  setInterval(pollJobs, 2500);
  setInterval(pollServer, 2000);
  setInterval(pollTelemetry, 2000);
}

let CHAT_HISTORY = [];
let CHAT_ABORT = null;

async function pollTelemetry() {
  try {
    const t = await fetch('/api/mmascout/telemetry').then(r => r.json());
    const grid = document.getElementById('tel-grid');
    let html = (t.gpus || []).map(g => {
      const pct = g.vram_total_mib ? Math.min(100, Math.round(100 * g.vram_used_mib / g.vram_total_mib)) : 0;
      const usedG = (g.vram_used_mib / 1024).toFixed(1);
      const totG = (g.vram_total_mib / 1024).toFixed(1);
      return `<div class="tel-card">
        <div class="row" style="justify-content:space-between;"><b>${esc(g.name)}</b><span style="color:#79c0ff">${g.gpu_util}% · ${g.temp_c}°C · ${g.power_w}W</span></div>
        <div class="meta">VRAM: <b>${usedG} / ${totG} GiB</b> (${pct}%)</div>
        <div class="bar-bg"><div class="bar-fg" style="width:${pct}%"></div></div>
      </div>`;
    }).join('');
    if (t.ram_total_gib) {
      const rpct = Math.min(100, Math.round(100 * t.ram_used_gib / t.ram_total_gib));
      html += `<div class="tel-card">
        <div class="row" style="justify-content:space-between;"><b>System RAM (Cold Experts)</b><span>${rpct}%</span></div>
        <div class="meta">Used: <b>${t.ram_used_gib} / ${t.ram_total_gib} GiB</b></div>
        <div class="bar-bg"><div class="bar-fg" style="width:${rpct}%; background:linear-gradient(90deg,#a371f7,#2f81f7);"></div></div>
      </div>`;
    }
    grid.innerHTML = html;
  } catch {}
}

async function runSpeedBench() {
  const btn = document.getElementById('srv-bench-btn');
  const out = document.getElementById('bench-out');
  btn.disabled = true;
  btn.textContent = 'Running Bench...';
  out.classList.remove('hidden');
  out.textContent = 'Running 1-slot + concurrent 4-slot throughput test (takes ~15-30s)...';
  try {
    const slots = parseInt(document.getElementById('srv-slots').value || '4', 10);
    const r = await fetch('/api/mmascout/bench', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ slots, max_tokens: 128 })
    }).then(x => x.json());
    if (!r.ok) {
      out.textContent = 'Bench error: ' + (r.error || 'failed');
    } else {
      out.textContent = `1-Slot: ${r.single_tps} tok/s (${r.single_tokens} tok)  |  ${r.slots}-Slot Concurrent: ${r.concurrent_per_req_tps} tok/s per-req · ${r.concurrent_agg_tps} agg tok/s (${r.concurrent_tokens} tok in ${r.concurrent_wall_s}s)`;
    }
  } catch (e) {
    out.textContent = 'Bench error: ' + e;
  } finally {
    btn.disabled = false;
    btn.textContent = '4-Slot Speed Test';
  }
}

function clearChat() {
  CHAT_HISTORY = [];
  document.getElementById('chat-box').innerHTML = '<div class="meta">Chat cleared.</div>';
}

function abortChat() {
  if (CHAT_ABORT) CHAT_ABORT.abort();
}

async function sendChat() {
  const inp = document.getElementById('chat-in');
  const text = inp.value.trim();
  if (!text) return;
  inp.value = '';
  const box = document.getElementById('chat-box');
  if (!CHAT_HISTORY.length) box.innerHTML = '';

  CHAT_HISTORY.push({ role: 'user', content: text });
  const uDiv = document.createElement('div');
  uDiv.className = 'msg user';
  uDiv.textContent = text;
  box.appendChild(uDiv);

  const aDiv = document.createElement('div');
  aDiv.className = 'msg asst';
  aDiv.innerHTML = '<details class="think-box hidden"><summary style="cursor:pointer;">Reasoning / Thinking</summary><div class="think-txt" style="margin-top:6px;"></div></details><div class="ans-txt">...</div><div class="msg-meta"></div>';
  box.appendChild(aDiv);
  box.scrollTop = box.scrollHeight;

  const thinkEl = aDiv.querySelector('.think-box');
  const thinkTxt = aDiv.querySelector('.think-txt');
  const ansTxt = aDiv.querySelector('.ans-txt');
  const metaEl = aDiv.querySelector('.msg-meta');

  const sendBtn = document.getElementById('chat-send-btn');
  const stopBtn = document.getElementById('chat-stop-btn');
  sendBtn.disabled = true;
  stopBtn.classList.remove('hidden');
  CHAT_ABORT = new AbortController();

  const sys = document.getElementById('chat-sys').value.trim();
  const msgs = sys ? [{ role: 'system', content: sys }, ...CHAT_HISTORY] : [...CHAT_HISTORY];
  const t0 = performance.now();
  let ans = '', think = '', toks = 0, firstTok = 0;

  try {
    const resp = await fetch('/api/mmascout/chat', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      signal: CHAT_ABORT.signal,
      body: JSON.stringify({
        messages: msgs,
        temperature: parseFloat(document.getElementById('chat-temp').value || '0.6'),
        max_tokens: parseInt(document.getElementById('chat-max').value || '2048', 10),
        stream: true,
      })
    });
    if (!resp.ok) {
      ansTxt.textContent = 'Error: ' + await resp.text();
      return;
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    ansTxt.textContent = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split('\n');
      buf = lines.pop() || '';
      for (const ln of lines) {
        const s = ln.trim();
        if (!s.startsWith('data:')) continue;
        const data = s.slice(5).trim();
        if (data === '[DONE]') continue;
        try {
          const obj = JSON.parse(data);
          const delta = (obj.choices && obj.choices[0] && obj.choices[0].delta) || {};
          if (delta.reasoning_content) {
            if (!firstTok) firstTok = performance.now();
            think += delta.reasoning_content;
            toks++;
            thinkEl.classList.remove('hidden');
            thinkTxt.textContent = think;
          }
          if (delta.content) {
            if (!firstTok) firstTok = performance.now();
            ans += delta.content;
            toks++;
            ansTxt.textContent = ans;
          }
          const dt = Math.max((performance.now() - (firstTok || t0)) / 1000, 0.05);
          const ttft = firstTok ? ((firstTok - t0) / 1000).toFixed(2) : '...';
          metaEl.textContent = `~${toks} chunks · ${(toks / dt).toFixed(1)} tok/s · TTFT ${ttft}s`;
          box.scrollTop = box.scrollHeight;
        } catch {}
      }
    }
    CHAT_HISTORY.push({ role: 'assistant', content: ans });
  } catch (e) {
    if (e.name !== 'AbortError') ansTxt.textContent = 'Error: ' + e;
  } finally {
    sendBtn.disabled = false;
    stopBtn.classList.add('hidden');
    CHAT_ABORT = null;
  }
}

async function serveLocal(idx) {
  const q = (document.getElementById('local-filter').value || '').trim().toLowerCase();
  const items = LOCAL_MODELS.filter(m => !q || m.name.toLowerCase().includes(q) || m.source.toLowerCase().includes(q) || m.path.toLowerCase().includes(q));
  const m = items[idx];
  if (!m) return;
  document.getElementById('srv-logs').classList.remove('hidden');
  const payload = {
    model: m.path,
    port: parseInt(document.getElementById('srv-port').value || '8095', 10),
    ctx: parseInt(document.getElementById('srv-ctx').value || '32768', 10),
    slots: parseInt(document.getElementById('srv-slots').value || '4', 10),
    open_browser: true,
  };
  await fetch('/api/mmascout/server/start', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify(payload)
  });
  showTab('chat', document.querySelectorAll('.tab')[1]);
  pollServer();
}

async function stopServer() {
  await fetch('/api/mmascout/server/stop', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' });
  pollServer();
}

async function pollServer() {
  try {
    const s = await fetch('/api/mmascout/server/status').then(r => r.json());
    const pill = document.getElementById('srv-pill');
    const title = document.getElementById('srv-title');
    const sub = document.getElementById('srv-sub');
    const openBtn = document.getElementById('srv-open-btn');
    const benchBtn = document.getElementById('srv-bench-btn');
    const stopBtn = document.getElementById('srv-stop-btn');
    const logs = document.getElementById('srv-logs');
    const st = (s.status || 'stopped').toUpperCase();
    pill.textContent = st;
    pill.className = 'pill ' + (s.status === 'running' ? 'ok' : (s.status === 'error' ? 'warn' : (s.status === 'stopped' ? '' : 'acc')));
    if (s.status === 'running') {
      title.textContent = 'LIVE: ' + s.model_name;
      sub.innerHTML = `OpenAI API (for OpenCode): <code>${esc(s.api_url)}</code> · <a href="${esc(s.url)}" target="_blank">Direct Engine UI</a>`;
      openBtn.classList.remove('hidden');
      benchBtn.classList.remove('hidden');
      stopBtn.classList.remove('hidden');
    } else if (s.status === 'starting' || s.status === 'downloading') {
      title.textContent = (s.status === 'downloading' ? 'Installing llama-server CUDA...' : 'Loading ' + s.model_name + '...');
      sub.textContent = 'Starting local CUDA engine on ' + s.url + ' ...';
      openBtn.classList.add('hidden');
      benchBtn.classList.add('hidden');
      stopBtn.classList.remove('hidden');
    } else if (s.status === 'error') {
      title.textContent = 'Server Error';
      sub.innerHTML = `<span style="color:#f85149">${esc(s.error || 'Failed to start')}</span>`;
      openBtn.classList.add('hidden');
      benchBtn.classList.add('hidden');
      stopBtn.classList.add('hidden');
    } else {
      title.textContent = 'Local Model Server (MMAScout-Nvidia)';
      const engName = s.engine_path ? s.engine_path.split(/[\\/]/).pop() : '';
      sub.innerHTML = engName
        ? `Engine ready: <code title="${esc(s.engine_path)}">${esc(engName)}</code> — click <b>Serve &amp; Chat</b> on any .basalt or .gguf model below.`
        : 'Click <b>Serve &amp; Chat</b> on any local .basalt or .gguf below to launch the unified MMAScout-Nvidia engine.';
      openBtn.classList.add('hidden');
      benchBtn.classList.add('hidden');
      stopBtn.classList.add('hidden');
    }
    if (s.tail) logs.textContent = s.tail;
  } catch {}
}

async function scanModels() {
  const btn = document.getElementById('scan-btn');
  const st = document.getElementById('scan-status');
  btn.disabled = true;
  btn.textContent = 'Scanning...';
  st.textContent = 'Scanning drives, Unsloth, HuggingFace, LM Studio, Ollama, and llama.cpp caches...';
  try {
    const extra = document.getElementById('scan-extra').value.trim();
    const res = await fetch('/api/mmascout/scan', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ extra_dirs: extra ? extra.split(';').map(s => s.trim()).filter(Boolean) : [] })
    }).then(r => r.json());
    LOCAL_MODELS = res.models || [];
    document.getElementById('local-count').textContent = LOCAL_MODELS.length;
    const outInput = document.getElementById('preset-out-dir');
    if (!outInput.value && res.default_out_dir) outInput.value = res.default_out_dir;
    st.innerHTML = `Found <b>${LOCAL_MODELS.length}</b> model(s) across <b>${(res.scanned_dirs || []).length}</b> locations in ${res.elapsed_ms} ms.`;
    renderLocalModels();
  } catch (e) {
    st.textContent = 'Scan error: ' + e;
  } finally {
    btn.disabled = false;
    btn.textContent = 'Scan My PC for Models';
  }
}

function renderLocalModels() {
  const q = (document.getElementById('local-filter').value || '').trim().toLowerCase();
  const grid = document.getElementById('local-grid');
  const items = LOCAL_MODELS.filter(m => !q || m.name.toLowerCase().includes(q) || m.source.toLowerCase().includes(q) || m.path.toLowerCase().includes(q));
  if (!items.length) {
    grid.innerHTML = '<div class="card"><div class="meta">No local models found yet. Click <b>2. Ready-Made Presets &amp; Downloads</b> to download a verified MMAScout model, or add a custom folder above and re-scan.</div></div>';
    return;
  }
  grid.innerHTML = items.map((m, idx) => `
    <div class="card">
      <div class="row" style="justify-content:space-between; align-items:center; gap:6px;">
        <div style="display:flex; flex-wrap:wrap; gap:4px;">
          <span class="pill ${m.format === 'basalt' ? 'acc' : (m.format === 'gguf' ? 'ok' : 'warn')}">${esc(m.engine || m.format.toUpperCase())}</span>
          <span class="pill" style="${m.has_bookends ? 'color:#3fb950; border-color:#238636;' : 'color:#8b949e; border-color:#30363d;'}">${esc(m.mode_label || (m.has_bookends ? 'MMAScout Bookends' : 'Stock Quant (Engine Only)'))}</span>
        </div>
        <span class="meta">${m.size_gib} GiB${m.shards > 1 ? ` · ${m.shards} shards` : ''}</span>
      </div>
      <h3 style="word-break:break-word; margin-top:6px;">${esc(m.name)}</h3>
      <div class="row" style="margin-top:auto; padding-top:8px; gap:6px;">
        ${(m.format === 'gguf' || m.format === 'basalt' || m.format === 'rad') ? `<button class="btn" style="flex:1; min-width:95px; padding:6px 10px; background:#238636;" onclick="serveLocal(${idx})">Serve &amp; Chat</button>` : ''}
        ${!m.has_bookends && m.format !== 'safetensors' ? `<button class="btn sec" style="flex:1; min-width:95px; padding:6px 10px;" onclick="pickLocal(${idx}, 'base')">Add Bookends</button>` : ''}
        ${m.format !== 'safetensors' ? `<button class="btn sec" style="flex:0 0 auto; min-width:70px; padding:6px 10px;" onclick="pickLocal(${idx}, 'inspect')">Inspect</button>` : ''}
      </div>
    </div>
  `).join('');
}

function pickLocal(idx, role) {
  const q = (document.getElementById('local-filter').value || '').trim().toLowerCase();
  const items = LOCAL_MODELS.filter(m => !q || m.name.toLowerCase().includes(q) || m.source.toLowerCase().includes(q) || m.path.toLowerCase().includes(q));
  const m = items[idx];
  if (!m) return;
  showTab('splice', document.querySelectorAll('.tab')[3]);
  if (role === 'inspect') {
    document.getElementById('inspect-path').value = m.path;
    doInspect();
    return;
  }
  if (role === 'base') {
    const fmt = m.format === 'basalt' ? 'basalt' : 'gguf';
    document.getElementById('sp-fmt').value = fmt;
    toggleFmt();
    document.getElementById('sp-base').value = m.path;
    const dot = m.path.lastIndexOf('.');
    const stem = dot > 0 ? m.path.slice(0, dot) : m.path;
    document.getElementById('sp-out').value = `${stem}-MMAScout-2L.${fmt}`;
  } else if (role === 'donor') {
    if (m.format === 'safetensors') {
      document.getElementById('sp-fmt').value = 'basalt';
      toggleFmt();
    }
    document.getElementById('sp-donor').value = m.path;
  }
}

function renderPresets() {
  const filt = document.getElementById('preset-filter').value;
  const grid = document.getElementById('preset-grid');
  const note = document.getElementById('preset-compat-note');
  const compatCount = PRESETS.filter(isPresetCompatible).length;
  const hiddenCount = PRESETS.length - compatCount;
  const items = PRESETS.filter(p => {
    if (filt === 'compatible') return isPresetCompatible(p);
    if (filt === 'all') return true;
    return p.format === filt;
  });
  if (note) {
    const fmts = (HW.supported_formats || ['gguf']).map(f => '.' + f).join(', ');
    note.innerHTML = filt === 'compatible'
      ? `Showing <b>${items.length}</b> preset(s) compatible with your hardware (<code>${esc(fmts)}</code>)${hiddenCount > 0 ? ` · <b>${hiddenCount}</b> incompatible format preset(s) hidden` : ''}.`
      : `Showing <b>${items.length}</b> of ${PRESETS.length} preset(s) (filter: <code>${esc(filt)}</code>).`;
  }
  if (!items.length) {
    grid.innerHTML = `<div class="card"><div class="meta">No presets match filter <b>${esc(filt)}</b> for your detected hardware (${esc((HW.supported_formats || []).join(', '))}).</div></div>`;
    return;
  }
  grid.innerHTML = items.map(p => {
    const ok = isPresetCompatible(p);
    const pillCls = p.format === 'basalt' ? 'acc' : (p.format === 'rad' ? 'warn' : 'ok');
    return `
    <div class="card" style="${ok ? '' : 'opacity:0.65; border-style:dashed;'}">
      <div class="row" style="justify-content:space-between; align-items:center;">
        <div>
          <span class="pill ${pillCls}">${p.format.toUpperCase()}</span>
          ${ok ? '' : '<span class="pill" style="color:#f85149; border-color:#f85149; margin-left:4px;">Incompatible HW</span>'}
        </div>
        <span class="meta">~${p.est_size_gib} GiB · ${p.base_quant} + ${p.bookends_per_end}L ${p.bookend_quant}</span>
      </div>
      <h3>${p.name}</h3>
      <div class="meta">Preset ID: <code>${p.id}</code> · Layers: ${p.layers.length ? p.layers.join(',') : 'full'}</div>
      <div class="verified">${p.verified}</div>
      <div style="margin-top:auto; padding-top:8px;">
        <button class="btn" ${ok ? '' : 'title="Warning: format does not match detected GPU"'} onclick="buildPreset('${p.id}', '${p.format}')">${p.prebuilt_hf ? 'Download Published Pack' : 'Build / Splice Preset'}</button>
      </div>
    </div>
  `;
  }).join('');
}

async function fetchHfRepo() {
  const url = document.getElementById('hf-repo-url').value.trim();
  const btn = document.getElementById('hf-fetch-btn');
  const st = document.getElementById('hf-status');
  const grid = document.getElementById('hf-grid');
  if (!url) return;
  btn.disabled = true;
  btn.textContent = 'Fetching...';
  st.textContent = 'Querying Hugging Face file tree...';
  grid.innerHTML = '';
  try {
    const r = await fetch('/api/mmascout/hf-list', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ url })
    }).then(x => x.json());
    if (!r.ok) {
      st.innerHTML = `<span style="color:#f85149">${esc(r.error || 'Failed to fetch repo')}</span>`;
      return;
    }
    const allModels = r.models || [];
    const compatModels = allModels.filter(m => m.compatible !== false);
    const hidden = allModels.length - compatModels.length;
    HF_MODELS = compatModels;
    const fmts = (r.supported_formats || HW.supported_formats || ['gguf']).map(f => '.' + f).join(', ');
    st.innerHTML = `Loaded <b>${HF_MODELS.length}</b> compatible model(s) (${esc(fmts)}) from <b>${esc(r.repo_id)}</b>${hidden > 0 ? ` · <span style="color:#d29922">${hidden} incompatible format file(s) hidden</span>` : ''} — click <b>Use as Base</b> or <b>Use as Donor</b>.`;
    grid.innerHTML = HF_MODELS.map((m, idx) => `
      <div class="card" style="padding:12px;">
        <div class="row" style="justify-content:space-between; align-items:center;">
          <span class="pill ${m.format === 'basalt' ? 'acc' : (m.format === 'rad' ? 'warn' : 'ok')}">${esc(m.format.toUpperCase())}</span>
          <span class="meta">${m.size_gib} GiB · ${m.shard_count > 1 ? m.shard_count + ' shards' : '1 file'}</span>
        </div>
        <h3 style="word-break:break-word; font-size:14px;">${esc(m.name)}</h3>
        <div class="row" style="margin-top:auto; padding-top:6px; gap:6px;">
          <button class="btn" style="flex:1; min-width:85px; padding:6px 10px;" onclick="pickHf(${idx}, 'base')">Use as Base</button>
          <button class="btn sec" style="flex:1; min-width:85px; padding:6px 10px;" onclick="pickHf(${idx}, 'donor')">Use as Donor</button>
        </div>
      </div>
    `).join('');
  } catch (e) {
    st.textContent = 'Error: ' + e;
  } finally {
    btn.disabled = false;
    btn.textContent = 'Fetch Repo Files';
  }
}

function pickHf(idx, role) {
  const m = HF_MODELS[idx];
  if (!m) return;
  const fmt = m.format === 'basalt' ? 'basalt' : 'gguf';
  document.getElementById('sp-fmt').value = fmt;
  toggleFmt();
  if (role === 'base') {
    document.getElementById('sp-base').value = m.joined_urls;
    const outDir = (document.getElementById('preset-out-dir').value || 'C:\\Models').trim().replace(/[\\/]+$/, '');
    document.getElementById('sp-out').value = `${outDir}\\${m.name}-MMAScout-2L.${fmt}`;
  } else {
    document.getElementById('sp-donor').value = m.joined_urls;
  }
}

async function copyServerLogs(btn) {
  try {
    const r = await fetch('/api/mmascout/server/status').then(x => x.json());
    const text = (r.tail || '').trim() || '(no engine logs yet)';
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
    } else {
      const ta = document.createElement('textarea');
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
    }
    if (btn) {
      const orig = btn.textContent;
      btn.textContent = 'Copied!';
      setTimeout(() => { btn.textContent = orig; }, 1400);
    }
  } catch (e) {
    alert('Failed to copy logs: ' + e);
  }
}

async function doInspect() {
  const path = document.getElementById('inspect-path').value.trim();
  if (!path) return;
  const pre = document.getElementById('inspect-out');
  pre.classList.remove('hidden');
  pre.textContent = 'Inspecting header...';
  const r = await fetch('/api/mmascout/inspect', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ path })
  }).then(x => x.json());
  pre.textContent = r.output || 'No output';
}

async function buildPreset(id, fmt) {
  const dir = document.getElementById('preset-out-dir').value.trim().replace(/[\\/]+$/, '');
  const out = `${dir}\\${id}.${fmt}`;
  await fetch('/api/mmascout/build', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ preset: id, out })
  });
  showTab('jobs', document.querySelectorAll('.tab')[4]);
  pollJobs();
}

async function startSplice() {
  const fmt = document.getElementById('sp-fmt').value;
  const payload = {
    format: fmt,
    base: document.getElementById('sp-base').value.trim(),
    donor: document.getElementById('sp-donor').value.trim(),
    out: document.getElementById('sp-out').value.trim(),
    bookends: parseInt(document.getElementById('sp-bookends').value || '2', 10),
    layers: document.getElementById('sp-layers').value.trim() || null,
    scope: document.getElementById('sp-scope').value,
    upgrade_embed: document.getElementById('sp-embed').checked,
  };
  if (!payload.base || !payload.donor || !payload.out) {
    alert('Please fill Base, Donor, and Output File Path.');
    return;
  }
  await fetch('/api/mmascout/splice', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify(payload)
  });
  showTab('jobs', document.querySelectorAll('.tab')[4]);
  pollJobs();
}

async function pollJobs() {
  const jobs = await fetch('/api/mmascout/jobs').then(r => r.json());
  document.getElementById('job-count').textContent = jobs.length;
  const el = document.getElementById('jobs-list');
  if (!jobs.length) {
    el.innerHTML = '<div class="meta">No build or splice jobs started yet.</div>';
    return;
  }
  el.innerHTML = jobs.map(j => `
    <div class="card">
      <div class="row" style="justify-content:space-between; align-items:center;">
        <b>${j.title}</b>
        <span class="pill ${j.status === 'succeeded' ? 'ok' : (j.status === 'failed' ? 'warn' : 'acc')}">${j.status.toUpperCase()} (${j.started_at})</span>
      </div>
      <pre>${(j.tail || 'Starting...').replace(/</g,'&lt;')}</pre>
    </div>
  `).join('');
}

init();
</script>
</body>
</html>
"""


def handle_api_request(method: str, path: str, body_bytes: bytes = b"") -> tuple[int, str, bytes] | None:
    """Shared handler used both by standalone mmascout_studio.py and embedded RadiSalt serve.server."""
    if method == "GET" and path in ("/studio", "/studio/"):
        return 200, "text/html; charset=utf-8", STUDIO_HTML.encode("utf-8")
    if method == "GET" and path == "/api/mmascout/hardware":
        return 200, "application/json", json.dumps(detect_hardware()).encode("utf-8")
    if method == "GET" and path == "/api/mmascout/presets":
        return 200, "application/json", json.dumps(load_presets()).encode("utf-8")
    if method == "GET" and path == "/api/mmascout/jobs":
        return 200, "application/json", json.dumps(list_jobs()).encode("utf-8")
    if method == "GET" and path == "/api/mmascout/scan":
        return 200, "application/json", json.dumps(scan_local_models()).encode("utf-8")
    if method == "GET" and path == "/api/mmascout/server/status":
        return 200, "application/json", json.dumps(get_server_status()).encode("utf-8")
    if method == "GET" and path == "/api/mmascout/telemetry":
        return 200, "application/json", json.dumps(get_live_telemetry()).encode("utf-8")

    if method == "POST" and path.startswith("/api/mmascout/"):
        payload = json.loads(body_bytes.decode("utf-8") or "{}")
        if path == "/api/mmascout/bench":
            res = run_concurrency_bench(
                slots=int(payload.get("slots", 4)),
                max_tokens=int(payload.get("max_tokens", 128)),
            )
            return 200, "application/json", json.dumps(res).encode("utf-8")
        if path == "/api/mmascout/server/start":
            res = start_local_server(
                model_path=payload.get("model", ""),
                port=int(payload.get("port", 8095)),
                ctx=int(payload.get("ctx", 32768)),
                slots=int(payload.get("slots", 4)),
                open_browser=bool(payload.get("open_browser", True)),
            )
            return 200, "application/json", json.dumps(res).encode("utf-8")
        if path == "/api/mmascout/server/stop":
            return 200, "application/json", json.dumps(stop_local_server()).encode("utf-8")
        if path == "/api/mmascout/scan":
            res = scan_local_models(payload.get("extra_dirs") or None)
            return 200, "application/json", json.dumps(res).encode("utf-8")
        if path == "/api/mmascout/hf-list":
            res = list_hf_repo_ggufs(payload.get("url", ""))
            return 200, "application/json", json.dumps(res).encode("utf-8")
        if path == "/api/mmascout/inspect":
            res = run_inspect(payload.get("path", ""))
            return 200, "application/json", json.dumps(res).encode("utf-8")
        if path == "/api/mmascout/build":
            cmd = [sys.executable, str(PACK_PY), "build", "--preset", payload["preset"], "--out", payload["out"]]
            job = start_job(f"Preset: {payload['preset']} -> {payload['out']}", cmd)
            return 200, "application/json", json.dumps({"id": job["id"], "status": job["status"]}).encode("utf-8")
        if path == "/api/mmascout/splice":
            fmt = payload.get("format", "gguf")
            if fmt == "gguf":
                cmd = [
                    sys.executable, str(PACK_PY), "splice-gguf",
                    "--base", payload["base"],
                    "--donor", payload["donor"],
                    "--out", payload["out"],
                    "--bookends", str(payload.get("bookends", 2)),
                    "--scope", payload.get("scope", "auto"),
                ]
                if payload.get("layers"):
                    cmd += ["--layers", payload["layers"]]
                if payload.get("upgrade_embed"):
                    cmd.append("--upgrade-embed")
            else:
                cmd = [
                    sys.executable, str(PACK_PY), "splice-basalt",
                    "--base", payload["base"],
                    "--checkpoint", payload["donor"],
                    "--out", payload["out"],
                    "--bookends", str(payload.get("bookends", 2)),
                    "--force",
                ]
                if payload.get("layers"):
                    cmd += ["--layers", payload["layers"]]
            job = start_job(f"Splice ({fmt}): {Path(payload['out']).name}", cmd)
            return 200, "application/json", json.dumps({"id": job["id"], "status": job["status"]}).encode("utf-8")
    return None


_MIME_MAP = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".webp": "image/webp",
    ".woff2": "font/woff2",
    ".json": "application/json; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
}


def _probe_backend_8095(port: int = 8095) -> dict | None:
    """Universal live backend probe for port 8095 (RadiSalt CUDA, llama-server GGUF, or Pascal sm_61)."""
    base = f"http://127.0.0.1:{port}"
    # 1. Try llama-server /slots (gives real per-slot active state, ctx, and decoded tokens)
    try:
        with urllib.request.urlopen(f"{base}/slots", timeout=0.35) as r:
            if r.status == 200:
                raw_slots = json.loads(r.read().decode("utf-8"))
                if isinstance(raw_slots, list):
                    model_id = ""
                    try:
                        with urllib.request.urlopen(f"{base}/v1/models", timeout=0.25) as mr:
                            md = json.loads(mr.read().decode("utf-8"))
                            if md.get("data"):
                                model_id = md["data"][0].get("id", "")
                    except Exception:
                        pass
                    slots = []
                    kv_used = 0
                    kv_total = 0
                    active = 0
                    for idx, s in enumerate(raw_slots):
                        busy = bool(s.get("is_processing"))
                        if busy:
                            active += 1
                        n_ctx = int(s.get("n_ctx") or 32768)
                        kv_total += n_ctx
                        nt = s.get("next_token") or [{}]
                        n_dec = int(nt[0].get("n_decoded", 0)) if isinstance(nt, list) and nt else 0
                        n_rem = int(s.get("n_past", 0) or n_dec)
                        kv_used += n_rem
                        slots.append({
                            "id": int(s.get("id", idx)),
                            "state": "generating" if busy else "idle",
                            "ctx": n_rem,
                            "max_ctx": n_ctx,
                            "tok_s": None,
                        })
                    return {
                        "backend": "MMAScout Engine",
                        "model": model_id or "GGUF Model (port 8095)",
                        "ctx": int(raw_slots[0].get("n_ctx") or 32768) if raw_slots else 32768,
                        "slots": slots,
                        "active": active,
                        "kv_used": kv_used,
                        "kv_total": kv_total or 32768,
                    }
    except Exception:
        pass

    # 2. Try RadiSalt CUDA or Pascal sm_61 /v1/models
    try:
        with urllib.request.urlopen(f"{base}/v1/models", timeout=0.35) as mr:
            if mr.status == 200:
                md = json.loads(mr.read().decode("utf-8"))
                data = md.get("data") or []
                model_id = data[0].get("id", "Active Model") if data else "Active Model"
                backend = "MMAScout-Nvidia" if ".basalt" in model_id.lower() else "MMAScout Engine (port 8095)"
                return {
                    "backend": backend,
                    "model": model_id,
                    "ctx": 65536,
                    "slots": [{"id": 0, "state": "idle", "ctx": 0, "max_ctx": 65536, "tok_s": None}],
                    "active": 0,
                    "kv_used": 0,
                    "kv_total": 65536,
                }
    except Exception:
        pass
    return None


def _build_basalt_state() -> dict:
    """Build the exact JSON state frame expected by Basalt's graphical Engine UI (engines/cuda/serve/web/)."""
    st = get_server_status()
    tel = get_live_telemetry()
    gpus_in = tel.get("gpus") or []
    ram = tel.get("ram") or {}
    ram_total = int(float(ram.get("total_gb") or 0) * (1024 ** 3))
    ram_used = int(float(ram.get("used_gb") or 0) * (1024 ** 3))

    gpus = []
    static_gpus = []
    for i, g in enumerate(gpus_in):
        mem_used = int(float(g.get("used_mb") or 0) * (1024 ** 2))
        mem_total = int(float(g.get("total_mb") or 0) * (1024 ** 2))
        gpus.append({
            "index": i,
            "name": g.get("name", f"GPU {i}"),
            "util": float(g.get("util_pct") or 0),
            "mem_used": mem_used,
            "mem_total": mem_total,
            "temp": float(g.get("temp_c") or 0),
            "power": float(g.get("power_w") or 0),
            "power_limit": float(g.get("power_lim_w") or 0) or None,
            "vram_parts": None,
        })
        static_gpus.append({
            "index": i,
            "name": g.get("name", f"GPU {i}"),
            "mem_total": mem_total,
        })

    srv_status = st.get("status", "stopped")
    model_name = st.get("model_name") or "No model loaded"
    backend_name = "MMAScout Engine"
    probe = _probe_backend_8095(int(st.get("port") or 8095))
    if probe is not None:
        srv_status = "running"
        if not st.get("model_name") or model_name == "No model loaded":
            model_name = probe["model"]
        backend_name = probe["backend"]

    with _METRICS_LOCK:
        active = int(_ENGINE_METRICS["active_reqs"])
        tok_s = _ENGINE_METRICS["live_tok_s"]
        pre_s = _ENGINE_METRICS["live_prompt_tok_s"]
        ctx = int((probe["ctx"] if probe else _ENGINE_METRICS["ctx"]) or 32768)
        n_slots = int((len(probe["slots"]) if probe else _ENGINE_METRICS["slots"]) or 2)
        if probe is not None and probe["active"] > active:
            active = probe["active"]
        reqs = list(_ENGINE_METRICS["requests"])[::-1][:50]
        totals = dict(_ENGINE_METRICS["totals"])
        best = {k: dict(v) for k, v in _ENGINE_METRICS["best"].items()}
        hist = _ENGINE_METRICS["history"]
        hist["ts"].append(int(time.time()))
        hist["decode"].append(tok_s or 0.0)
        hist["prefill"].append(pre_s or 0.0)
        hist["gpu_util"].append(gpus[0]["util"] if gpus else 0.0)
        hist["vram_used"].append(gpus[0]["mem_used"] if gpus else 0)
        hist["ram_used"].append(ram_used)
        for k in hist:
            if len(hist[k]) > 60:
                hist[k] = hist[k][-60:]
        hist_copy = {k: list(v) for k, v in hist.items()}

    if srv_status in ("starting", "downloading"):
        live_state = "loading"
    elif srv_status != "running":
        live_state = "unloaded"
    elif active > 0:
        live_state = "generating"
    else:
        live_state = "idle"

    if probe is not None and probe.get("slots"):
        slot_rows = probe["slots"]
        kv_used = probe.get("kv_used", 0)
        kv_total = probe.get("kv_total", ctx)
    else:
        slot_rows = [
            {
                "id": i,
                "state": "generating" if (i < active and srv_status == "running") else "idle",
                "ctx": 0,
                "max_ctx": ctx,
                "tok_s": tok_s if (i == 0 and active > 0) else None,
            }
            for i in range(n_slots)
        ]
        kv_used = 0
        kv_total = ctx

    return {
        "engine": {
            "model": model_name,
            "max_context": ctx,
            "version": f"MMAScout {STUDIO_VERSION}",
            "backend": backend_name,
            "spill": None,
            "expert_total": None,
        },
        "live": {
            "state": live_state,
            "tok_s": tok_s,
            "prompt_tok_s": pre_s,
            "load": {"pct": 50, "phase": srv_status} if live_state == "loading" else None,
            "queued": 0,
            "slots": {"total": n_slots, "active": active, "queue_depth": 0},
            "queue": [],
            "kv": {"used": kv_used, "total": kv_total},
            "preempted": None,
        },
        "slots": slot_rows if srv_status == "running" else [],
        "models": [{"id": model_name, "loaded": srv_status == "running", "state": live_state}] if (srv_status == "running" and model_name != "No model loaded") else [],
        "requests": reqs,
        "best": best,
        "started": _ENGINE_STARTED,
        "totals": totals,
        "conversation": {},
        "hardware": {"gpus": gpus, "ram_used": ram_used, "ram_total": ram_total},
        "hardware_static": {"gpus": static_gpus, "ram_total": ram_total},
        "history": hist_copy,
    }


_ENGINE_OVERLAY_HTML = f"""
<div id="mmascout-bar" style="position:fixed;bottom:12px;right:14px;z-index:99999;display:flex;gap:8px;align-items:center;background:rgba(13,17,23,.92);border:1px solid #30363d;border-radius:999px;padding:6px 12px;font-family:system-ui,-apple-system,sans-serif;font-size:12px;color:#e6edf3;box-shadow:0 6px 20px rgba(0,0,0,.45);backdrop-filter:blur(8px);">
  <span style="color:#3fb950;font-weight:700;">MMAScout {STUDIO_VERSION}</span>
  <a href="/studio" style="color:#79c0ff;text-decoration:none;font-weight:600;padding:2px 8px;border:1px solid #30363d;border-radius:999px;">Studio / Models</a>
  <button type="button" onclick="(async(b)=>{{try{{const r=await fetch('/api/mmascout/server/status').then(x=>x.json());await navigator.clipboard.writeText((r.tail||'').trim()||'(no logs)');const o=b.textContent;b.textContent='Copied!';setTimeout(()=>b.textContent=o,1400);}}catch(e){{alert(e);}}}})(this)" style="background:#21262d;color:#e6edf3;border:1px solid #30363d;border-radius:999px;padding:2px 10px;cursor:pointer;font-size:12px;font-weight:600;">Copy Logs</button>
</div>
"""


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, ctype: str, data: bytes):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _serve_engine_static(self, rel: str):
        web_dir = _find_engine_web_dir()
        if not web_dir:
            self._send(503, "text/html; charset=utf-8",
                       b"<h2>MMAScout Engine UI assets not found yet.</h2><p>Relaunch MMAScout-Studio.exe to sync <code>web/</code>, or return to <a href='/studio'>Studio</a>.</p>")
            return
        safe_rel = rel.lstrip("/")
        if not safe_rel or safe_rel == "index.html":
            p = web_dir / "index.html"
            if not p.exists():
                self._send(404, "text/plain", b"index.html missing")
                return
            html = p.read_text(encoding="utf-8", errors="replace")
            if "</body>" in html:
                html = html.replace("</body>", _ENGINE_OVERLAY_HTML + "\n</body>")
            else:
                html += _ENGINE_OVERLAY_HTML
            self._send(200, "text/html; charset=utf-8", html.encode("utf-8"))
            return
        if safe_rel.startswith("web/"):
            safe_rel = safe_rel[4:]
        target = (web_dir / safe_rel).resolve()
        if not str(target).startswith(str(web_dir.resolve())) or not target.is_file():
            self._send(404, "text/plain", b"Not found")
            return
        ctype = _MIME_MAP.get(target.suffix.lower(), "application/octet-stream")
        self._send(200, ctype, target.read_bytes())

    def _stream_basalt_state(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        tick = 0
        try:
            while True:
                port = int(get_server_status().get("port") or 8095)
                if tick % 3 == 0:
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state/stream", timeout=1.5) as upstream:
                            if upstream.status == 200:
                                for raw_line in upstream:
                                    self.wfile.write(raw_line)
                                    if raw_line in (b"\n", b"\r\n"):
                                        self.wfile.flush()
                                return
                    except Exception:
                        pass
                frame = b"event: state\ndata: " + json.dumps(_build_basalt_state(), ensure_ascii=False).encode("utf-8") + b"\n\n"
                self.wfile.write(frame)
                self.wfile.flush()
                tick += 1
                time.sleep(1.0)
        except OSError:
            pass

    def _stream_basalt_logs(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        sent = 0
        tick = 0
        try:
            while True:
                port = int(get_server_status().get("port") or 8095)
                if tick % 4 == 0:
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/logs/stream", timeout=1.5) as upstream:
                            if upstream.status == 200:
                                for raw_line in upstream:
                                    self.wfile.write(raw_line)
                                    if raw_line in (b"\n", b"\r\n"):
                                        self.wfile.flush()
                                return
                    except Exception:
                        pass
                with _SRV_LOCK:
                    lines = list(_SRV_STATE["lines"])
                if sent < len(lines):
                    for idx in range(sent, len(lines)):
                        line = lines[idx]
                        lvl = "warn" if (" W " in line or "error" in line.lower()) else "info"
                        payload = json.dumps({"seq": idx, "level": lvl, "line": line}, ensure_ascii=False)
                        self.wfile.write(f"event: log\ndata: {payload}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    sent = len(lines)
                else:
                    self.wfile.write(b": heartbeat\n\n")
                    self.wfile.flush()
                tick += 1
                time.sleep(0.5)
        except OSError:
            pass

    def _proxy_chat_completions(self, body: bytes):
        st = get_server_status()
        if st["status"] != "running":
            self._send(503, "application/json", json.dumps({"error": {"message": "No local model running. Click Serve & Chat on a .gguf in Studio first."}}).encode("utf-8"))
            return
        t0 = time.perf_counter()
        t_first = None
        out_chunks = 0
        with _METRICS_LOCK:
            _ENGINE_METRICS["active_reqs"] += 1
        try:
            req = urllib.request.Request(
                st["url"] + "/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                self.send_response(resp.status)
                self.send_header("Content-Type", resp.headers.get("Content-Type", "text/event-stream"))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                while True:
                    chunk = resp.read(1024)
                    if not chunk:
                        break
                    if t_first is None:
                        t_first = time.perf_counter()
                    out_chunks += chunk.count(b'"content"') + chunk.count(b'"reasoning_content"')
                    dt_gen = max(0.05, time.perf_counter() - (t_first or t0))
                    with _METRICS_LOCK:
                        _ENGINE_METRICS["live_tok_s"] = round(out_chunks / dt_gen, 1)
                    self.wfile.write(chunk)
                    self.wfile.flush()
        except Exception as exc:
            try:
                self._send(502, "text/plain", f"Chat proxy error: {exc}".encode("utf-8"))
            except Exception:
                pass
        finally:
            ttft_ms = round(((t_first or time.perf_counter()) - t0) * 1000.0, 1)
            dt_gen = max(0.05, time.perf_counter() - (t_first or t0))
            tok_s = round(out_chunks / dt_gen, 1) if out_chunks > 0 else 0.0
            with _METRICS_LOCK:
                _ENGINE_METRICS["active_reqs"] = max(0, _ENGINE_METRICS["active_reqs"] - 1)
                if _ENGINE_METRICS["active_reqs"] == 0:
                    _ENGINE_METRICS["live_tok_s"] = None
                _ENGINE_METRICS["req_seq"] += 1
                rec = {
                    "id": _ENGINE_METRICS["req_seq"],
                    "time": int(time.time()),
                    "model": st.get("model_name", ""),
                    "api": "/v1/chat/completions",
                    "prompt_tokens": 0,
                    "output_tokens": out_chunks,
                    "reused": 0,
                    "prompt_ms": ttft_ms,
                    "ttft_ms": ttft_ms,
                    "decode_tok_s": tok_s,
                    "slot": 0,
                }
                _ENGINE_METRICS["requests"].append(rec)
                if len(_ENGINE_METRICS["requests"]) > 100:
                    _ENGINE_METRICS["requests"] = _ENGINE_METRICS["requests"][-100:]
                _ENGINE_METRICS["totals"]["requests"] += 1
                _ENGINE_METRICS["totals"]["completion_tokens"] += out_chunks
                if tok_s > _ENGINE_METRICS["best"].get("decode", {}).get("tok_s", 0):
                    _ENGINE_METRICS["best"]["decode"] = {"tok_s": tok_s, "id": rec["id"], "time": rec["time"], "output_tokens": out_chunks}

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        if path == "/engine":
            self.send_response(302)
            self.send_header("Location", "/engine/")
            self.end_headers()
            return
        if path in ("/api/state/stream", "/engine/api/state/stream"):
            self._stream_basalt_state()
            return
        if path in ("/api/logs/stream", "/engine/api/logs/stream"):
            self._stream_basalt_logs()
            return
        if path in ("/v1/models", "/engine/v1/models"):
            probe = _probe_backend_8095(8095)
            st = get_server_status()
            mname = (probe["model"] if probe else None) or st.get("model_name")
            models = [{"id": mname, "object": "model"}] if mname else []
            self._send(200, "application/json", json.dumps({"object": "list", "data": models}).encode("utf-8"))
            return
        if path in ("/api/model/settings", "/engine/api/model/settings"):
            self._send(200, "application/json", json.dumps({"settings": {}}).encode("utf-8"))
            return
        if path in ("/api/monitor", "/engine/api/monitor"):
            self._send(200, "application/json", json.dumps({"entries": []}).encode("utf-8"))
            return
        if path in ("/api/docs/search", "/api/salty/config", "/engine/api/docs/search", "/engine/api/salty/config"):
            self._send(200, "application/json", json.dumps({"results": [], "version": STUDIO_VERSION}).encode("utf-8"))
            return
        if path == "/desktop":
            self._send(200, "text/html; charset=utf-8", _DESKTOP_SHELL_HTML.encode("utf-8"))
            return
        if path == "/":
            self._serve_engine_static("index.html")
            return
        if path.startswith("/engine/"):
            self._serve_engine_static(path[len("/engine/"):])
            return
        res = handle_api_request("GET", path)
        if res is None:
            # Serve unified Engine UI static assets (app.js, app.css, etc.) at root too
            web_dir = _find_engine_web_dir()
            if web_dir and (web_dir / path.lstrip("/")).is_file():
                self._serve_engine_static(path.lstrip("/"))
                return
            self._send(404, "text/plain", b"Not found")
        else:
            self._send(*res)

    def do_POST(self):
        path = urllib.parse.urlsplit(self.path).path
        n = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(n) if n > 0 else b""
        if path in ("/api/mmascout/chat", "/engine/v1/chat/completions"):
            self._proxy_chat_completions(body)
            return
        if path in ("/engine/api/model/settings", "/engine/api/monitor/clear", "/engine/api/pricing"):
            self._send(200, "application/json", b'{"ok":true}')
            return
        if path == "/engine/api/totals-reset":
            with _METRICS_LOCK:
                _ENGINE_METRICS["totals"] = {"since": int(time.time()), "requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
            self._send(200, "application/json", b'{"ok":true}')
            return
        res = handle_api_request("POST", path, body)
        if res is None:
            self._send(404, "text/plain", b"Not found")
        else:
            self._send(*res)


_DESKTOP_SHELL_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>MMAScout Desktop · Engine &amp; Config</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; height: 100%; background: #0b0e14; color: #e6edf3; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; overflow: hidden; }
  .shell { display: flex; flex-direction: column; height: 100vh; }
  .bar {
    height: 44px; min-height: 44px; background: #111622; border-bottom: 1px solid #232b3a;
    display: flex; align-items: center; gap: 10px; padding: 0 14px; user-select: none;
  }
  .brand { font-weight: 700; font-size: 13.5px; letter-spacing: 0.3px; color: #f0f6fc; display: flex; align-items: center; gap: 8px; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: #6e7681; display: inline-block; }
  .dot.on { background: #3fb950; box-shadow: 0 0 8px #3fb950; }
  .dot.starting { background: #d29922; }
  .tabs { display: flex; gap: 6px; margin-left: 10px; }
  .tab {
    background: transparent; color: #9aa7b8; border: 1px solid transparent; border-radius: 6px;
    padding: 5px 12px; font-size: 12.5px; font-weight: 600; cursor: pointer;
  }
  .tab:hover { color: #e6edf3; background: #1b2232; }
  .tab.active { background: #1f6feb; color: #fff; border-color: #388bfd; }
  .spacer { flex: 1; }
  .status { font-size: 12px; color: #9aa7b8; display: flex; align-items: center; gap: 8px; }
  .pill { background: #161d2b; border: 1px solid #263145; border-radius: 999px; padding: 3px 10px; font-size: 11.5px; color: #c9d1d9; }
  .stage { flex: 1; display: flex; min-height: 0; position: relative; }
  .pane { flex: 1; height: 100%; border: 0; background: #0b0e14; min-width: 0; }
  .pane.hidden { display: none; }
  .pane.left-split { flex: 0 0 42%; border-right: 1px solid #232b3a; }
</style>
</head>
<body>
<div class="shell">
  <div class="bar">
    <div class="brand"><span id="dot" class="dot"></span>MMAScout Desktop</div>
    <div class="tabs">
      <button id="t-engine" class="tab active" onclick="setMode('engine')">Engine UI (Swarm &amp; Logs)</button>
      <button id="t-studio" class="tab" onclick="setMode('studio')">Studio &amp; Config</button>
      <button id="t-split"  class="tab" onclick="setMode('split')">Split View</button>
    </div>
    <div class="spacer"></div>
    <div class="status">
      <a href="https://paypal.me/flopster" target="_blank" rel="noopener noreferrer" class="tab" style="text-decoration:none;border-color:#2f5a94;color:#58a6ff;">Help Me Test More Hardware</a>
      <span id="srv-pill" class="pill">Engine: idle</span>
      <button class="tab" onclick="reloadActive()">Reload</button>
    </div>
  </div>
  <div class="stage">
    <iframe id="f-studio" class="pane hidden" src="/studio"></iframe>
    <iframe id="f-engine" class="pane" src="/engine/"></iframe>
  </div>
</div>
<script>
  let mode = 'engine';
  function setMode(m) {
    mode = m;
    const fs = document.getElementById('f-studio');
    const fe = document.getElementById('f-engine');
    ['engine','studio','split'].forEach(k => document.getElementById('t-'+k).classList.toggle('active', k === m));
    fs.classList.remove('hidden', 'left-split');
    fe.classList.remove('hidden');
    if (m === 'engine') { fs.classList.add('hidden'); }
    else if (m === 'studio') { fe.classList.add('hidden'); }
    else { fs.classList.add('left-split'); }
  }
  function reloadActive() {
    if (mode === 'studio') document.getElementById('f-studio').contentWindow.location.reload();
    else if (mode === 'engine') document.getElementById('f-engine').contentWindow.location.reload();
    else {
      document.getElementById('f-studio').contentWindow.location.reload();
      document.getElementById('f-engine').contentWindow.location.reload();
    }
  }
  async function poll() {
    try {
      const r = await fetch('/api/mmascout/server/status');
      const d = await r.json();
      const dot = document.getElementById('dot');
      const pill = document.getElementById('srv-pill');
      dot.className = 'dot' + (d.status === 'running' ? ' on' : (d.status === 'starting' ? ' starting' : ''));
      const m = d.model_name ? (' · ' + d.model_name) : '';
      pill.textContent = 'Engine: ' + (d.status || 'stopped') + m;
    } catch (_) {}
  }
  poll();
  setInterval(poll, 2500);
</script>
</body>
</html>
"""


def _open_desktop_window(url: str) -> None:
    """Open url in a clean native Windows app window (Edge/Chrome --app mode), falling back to browser."""
    if os.name == "nt":
        profile = str(Path(tempfile.gettempdir()) / "mmascout-desktop-profile")
        candidates = [
            Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
            Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
            Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
            Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        ]
        for exe in candidates:
            if exe.exists():
                try:
                    subprocess.Popen([
                        str(exe),
                        f"--app={url}",
                        "--start-maximized",
                        f"--user-data-dir={profile}",
                    ])
                    return
                except Exception:
                    pass
    webbrowser.open(url)


def _cli_remote(cmd: str, rest: list[str], host: str, port: int) -> int:
    """Control an already-running MMAScout Desktop / Studio daemon over HTTP without starting a new head."""
    base = f"http://{host}:{port}"

    def _req(method: str, path: str, payload: dict | None = None) -> dict:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception as e:
            print(f"[mmascout] Could not reach running Desktop daemon at {base}: {e}", file=sys.stderr)
            print(f"           Start it once with: mmascout --desktop", file=sys.stderr)
            sys.exit(1)

    if cmd == "status":
        st = _req("GET", "/api/mmascout/server/status")
        tel = _req("GET", "/api/mmascout/telemetry")
        gpus = tel.get("gpus") or []
        g_txt = ", ".join(f"{g.get('name')} ({g.get('used_mb')}/{g.get('total_mb')} MiB, {g.get('util_pct')}%)" for g in gpus) or "no GPU"
        print(f"Daemon : {base}")
        print(f"Engine : {st.get('status')} | model={st.get('model_name') or 'none'} | port={st.get('port')}")
        print(f"GPUs   : {g_txt}")
        return 0

    if cmd == "models":
        res = _req("GET", "/api/mmascout/scan")
        for m in res.get("models") or []:
            tag = "BOOKENDS" if m.get("has_bookends") else "STOCK"
            print(f"[{tag:8}] {m.get('size_gb', 0):6.2f} GB | {m.get('engine_label',''):16} | {m.get('path')}")
        return 0

    if cmd == "start":
        sp = argparse.ArgumentParser(prog="mmascout start")
        sp.add_argument("model", help="Path (or partial name) of .basalt, .gguf, or .rad model")
        sp.add_argument("--engine-port", type=int, default=8095)
        sp.add_argument("--ctx", type=int, default=32768)
        sp.add_argument("--slots", type=int, default=4)
        sa = sp.parse_args(rest)
        model_path = sa.model
        if not Path(model_path).exists():
            # Allow substring match against discovered local models
            lm = _req("GET", "/api/mmascout/scan").get("models") or []
            matches = [m["path"] for m in lm if sa.model.lower() in (m.get("name", "") + m.get("path", "")).lower()]
            if len(matches) == 1:
                model_path = matches[0]
            elif len(matches) > 1:
                print(f"Ambiguous model '{sa.model}'. Matches:", file=sys.stderr)
                for p in matches[:10]:
                    print("  ", p, file=sys.stderr)
                return 2
        res = _req("POST", "/api/mmascout/server/start", {
            "model": model_path,
            "port": sa.engine_port,
            "ctx": sa.ctx,
            "slots": sa.slots,
            "open_browser": False,
        })
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if cmd == "stop":
        res = _req("POST", "/api/mmascout/server/stop", {})
        print(json.dumps(res, indent=2))
        return 0

    if cmd == "logs":
        st = _req("GET", "/api/mmascout/server/status")
        for line in (st.get("lines") or [])[-40:]:
            print(line)
        return 0

    if cmd == "convert":
        pack_py = REPO_ROOT / "tools" / "mmascout_pack.py"
        if not pack_py.exists():
            print(f"Converter not found: {pack_py}", file=sys.stderr)
            return 1
        rc = subprocess.call([sys.executable, str(pack_py), *rest])
        return int(rc)

    print(f"Unknown command: {cmd}", file=sys.stderr)
    return 2


def main():
    # Support headless CLI control subcommands against the running Desktop daemon:
    #   mmascout status | models | start <model> | stop | logs | convert <args...>
    subcmds = {"status", "models", "start", "stop", "logs", "convert"}
    argv = sys.argv[1:]
    host = os.environ.get("MMASCOUT_HOST", "127.0.0.1")
    port = int(os.environ.get("MMASCOUT_PORT", "8089"))
    if argv and argv[0] in subcmds:
        sys.exit(_cli_remote(argv[0], argv[1:], host, port))

    ap = argparse.ArgumentParser(description="MMAScout Unified Studio & Desktop UI")
    ap.add_argument("--host", default=host)
    ap.add_argument("--port", type=int, default=port)
    ap.add_argument("--open", action="store_true", help="Open Desktop UI window automatically")
    ap.add_argument("--desktop", action="store_true", help="Open native Windows Desktop UI wrapper (/desktop)")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    desktop_url = f"http://{args.host}:{args.port}/desktop"
    studio_url = f"http://{args.host}:{args.port}/studio"
    print(f"MMAScout Desktop listening on {desktop_url} (Studio: {studio_url})", flush=True)
    if args.desktop or (args.open and os.name == "nt"):
        threading.Timer(0.4, lambda: _open_desktop_window(desktop_url)).start()
    elif args.open:
        threading.Timer(0.4, lambda: webbrowser.open(studio_url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
