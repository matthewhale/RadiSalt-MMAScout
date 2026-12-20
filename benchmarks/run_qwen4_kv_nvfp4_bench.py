"""Benchmark Basalt v0.9.0+ with --kv nvfp4 (4-bit NVFP4 KV cache, 262k ctx) on Qwen4-35B-A3B-NVFP4.
Tests exact VRAM footprint, Context/VRAM ratio, tok/s, GSM8K-8, HumanEval-8, and AIME 2026 (#1-8 + #15 + #30 at 262k).
"""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SWEEP = REPO_ROOT / "benchmarks"
BASALT_LATEST = Path(os.environ.get("RADISALT_CUDA_DIR", str(REPO_ROOT / "engines" / "cuda")))
ENGINE_BIN = BASALT_LATEST / "bin" / ("basalt.exe" if os.name == "nt" else "basalt")
PY = sys.executable
BASALT_PY = str(BASALT_LATEST / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
MODEL_DIR = Path(os.environ.get("RADISALT_MODEL_DIR", str(REPO_ROOT / "models" / "local")))
LOG_DIR = Path(os.environ.get("RADISALT_LOG_DIR", str(REPO_ROOT / "logs")))
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG = LOG_DIR / "qwen4-kv-nvfp4-serve.log"
AIME_OUT = LOG_DIR / "qwen4-kv-nvfp4-aime2026.jsonl"
PORT = 8093


def wait_models(port: int, timeout_s: int = 240) -> bool:
    deadline = time.time() + timeout_s
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                body = json.loads(r.read())
            data = (body.get("data") or [{}])[0]
            status = ((data.get("status") or {}).get("value")) or "ready"
            if status in ("loaded", "ready", "awake"):
                return True
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            pass
        time.sleep(2)
    return False


def main() -> int:
    if AIME_OUT.exists():
        AIME_OUT.unlink()

    py_exe = BASALT_PY if Path(BASALT_PY).exists() else PY
    cmd = [
        py_exe, "-m", "serve.server",
        "--engine-bin", str(ENGINE_BIN),
        "--model", str(MODEL_DIR / "Qwen4-35B-A3B-NVFP4-MMAScout.basalt"),
        "--host", "127.0.0.1", "--port", str(PORT), "--gpu", "0",
        "--max-context", "262144", "--max-running", "1", "--kv", "nvfp4", "--fit-max-tokens",
        "--vision", "off", "--resident-experts", "--ple-io", "direct",
        "--vram-reserve-mib", "800", "--ram-reserve-mib", "2048",
        "--alias", "qwen4-35b-a3b-nvfp4-kv4",
    ]
    t_load0 = time.perf_counter()
    print("Launching basalt-latest v0.9.0+ (--kv nvfp4, 262k ctx)...", flush=True)
    log_fh = open(LOG, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(BASALT_LATEST), stdout=log_fh, stderr=subprocess.STDOUT)

    try:
        if not wait_models(PORT, timeout_s=240):
            print("ERROR: server did not become ready. Log tail:", flush=True)
            log_fh.flush()
            print(LOG.read_text(encoding="utf-8", errors="ignore")[-2500:], flush=True)
            return 1

        load_s = time.perf_counter() - t_load0
        log_fh.flush()
        print(f"Ready on port 8093 in {load_s:.1f}s! Key VRAM / KV lines from log:", flush=True)
        for line in LOG.read_text(encoding="utf-8", errors="ignore").splitlines():
            if any(k in line.lower() for k in ("kv", "vram", "memory", "nvfp4", "context", "resident", "session")):
                print("  LOG:", line[:180], flush=True)

        env = os.environ.copy()
        env.update({
            "SHORT_AIME_PORT": str(PORT),
            "SHORT_AIME_MODEL": "qwen4-35b-a3b-nvfp4-kv4",
            "SHORT_AIME_LABEL": "Basalt v0.9 + KV-NVFP4 (262k)",
            "SHORT_AIME_ENGINE": "basalt-kv-nvfp4",
            "SHORT_AIME_QUANT": "NVFP4+KV4",
            "SHORT_AIME_EFFORT": "medium",
            "SHORT_AIME_TEMP": "0.55",
        })

        print("\n=== 1. GSM8K-8 (Basalt v0.9 + KV-NVFP4, 262k ctx) ===", flush=True)
        subprocess.run([PY, str(SWEEP / "short_gsm.py")], env=env, check=False)

        print("\n=== 2. HumanEval-8 (Basalt v0.9 + KV-NVFP4, 262k ctx) ===", flush=True)
        subprocess.run([PY, str(SWEEP / "short_he.py")], env=env, check=False)

        print("\n=== 3. AIME 2026 (#1-8 + #15 + #30 @ 262k ctx, max_tokens=131072) ===", flush=True)
        sys.path.insert(0, str(SWEEP))
        os.environ.update({
            "SHORT_AIME_PORT": str(PORT),
            "SHORT_AIME_MODEL": "qwen4-35b-a3b-nvfp4-kv4",
            "SHORT_AIME_LABEL": "Basalt v0.9 + KV-NVFP4 (262k)",
            "SHORT_AIME_ENGINE": "basalt-kv-nvfp4",
            "SHORT_AIME_QUANT": "NVFP4+KV4",
            "SHORT_AIME_EFFORT": "medium",
            "SHORT_AIME_TEMP": "1.0",
            "SHORT_AIME_MAX_TOKENS": "131072",
            "SHORT_AIME_OUT": str(AIME_OUT),
        })
        import aime2026 as a
        target_names = {f"aime2026-{i:02d}" for i in (1, 2, 3, 4, 5, 6, 7, 8, 15, 30)}
        items = [it for it in a.problems() if it["name"] in target_names]
        ok = 0
        for it in items:
            prompt = (
                "Solve the AIME 2026 problem. Put the final integer answer (0 to 999) alone on the last line.\n\n"
                + it["q"]
            )
            content, reasoning, wall, resp, finish = a.chat_retry(prompt)
            got = a.aime_answer(content, reasoning)
            same = (got == it["a"])
            ok += int(same)
            comp = (resp.get("usage") or {}).get("completion_tokens") or 0
            prompt_tok = (resp.get("usage") or {}).get("prompt_tokens") or 0
            timings = resp.get("timings") or {}
            tps = round(float(timings.get("predicted_per_second") or (comp / wall if wall else 0)), 1)
            prefill_tps = round(float(timings.get("prompt_per_second") or 0), 1)
            hot_ttft_ms = round(float(timings.get("prompt_ms") or 0), 1)
            row = {
                "name": it["name"],
                "expected": it["a"],
                "got": got,
                "ok": same,
                "tok": comp,
                "prompt_tok": prompt_tok,
                "cold_load_s": round(load_s, 1),
                "hot_ttft_ms": hot_ttft_ms,
                "prefill_tps": prefill_tps,
                "tps": tps,
                "finish_reason": finish,
                "wall_s": round(wall, 1),
            }
            with AIME_OUT.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            print(
                f"  {it['name']} ok={same} got={got} exp={it['a']} | hot_ttft={hot_ttft_ms}ms ({prefill_tps} t/s) "
                f"| out={comp}t @ {tps} tok/s wall={wall:.1f}s finish={finish} [running {ok}/{len(items)}]",
                flush=True,
            )
        print(f"AIME2026-KV-NVFP4 (10 targeted incl #15 & #30): {ok}/{len(items)}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_fh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
