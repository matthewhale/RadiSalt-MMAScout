"""Smoke & speed + IFEval benchmark for DeepSeek-V4.1-Flash-1214 (552B-A16B) on RadiSalt CUDA."""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_bookend_sweep as B

BASALT = r"E:\Projects\InferenceWork\basalt-latest"
BASALT_PY = r"E:\Tools\basalt\basalt-v0.7.0-windows-x64\.venv\Scripts\python.exe"
ENGINE_BIN = BASALT + r"\bin\basalt.exe"
MODEL = r"E:\Models\basalt\DeepSeek-V4.1-Flash-1214-01.basalt"
PORT = 8095
OUT_DIR = Path(r"C:\Projects\RadiSalt-MMAScout\benchmarks\results")
LOG = OUT_DIR / "deepseek_v41_flash_smoke.log"


def main() -> None:
    cmd = [
        BASALT_PY, "-m", "serve.server",
        "--engine-bin", ENGINE_BIN,
        "--model", MODEL,
        "--host", "127.0.0.1", "--port", str(PORT), "--gpu", "0",
        "--max-context", "32768", "--max-running", "1",
        "--kv", "fp8", "--fit-max-tokens",
        "--checkpoint-pool-mib", "4096", "--ram-reserve-mib", "6144",
        "--stall-seconds", "300", "--request-lines",
        "--spec", "0", "--vision", "off", "--ple-io", "direct",
        "--alias", "deepseek-v41-flash",
    ]
    print("Launching DeepSeek-V4.1-Flash-1214 (552B-A16B) on port 8095...", flush=True)
    t0 = time.perf_counter()
    fh = open(LOG, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=BASALT, stdout=fh, stderr=subprocess.STDOUT)
    try:
        ready = False
        while time.perf_counter() - t0 < 300:
            if proc.poll() is not None:
                fh.close()
                tail = LOG.read_text(errors="replace")[-2000:]
                print(f"EXITED EARLY ({proc.returncode}):\n{tail}", flush=True)
                sys.exit(1)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=3) as r:
                    body = json.loads(r.read())
                st = (((body.get("data") or [{}])[0].get("status") or {}).get("value")) or "ready"
                if st in ("loaded", "ready", "awake"):
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(2.0)

        if not ready:
            raise TimeoutError("DeepSeek did not become ready in 300s")

        load_s = round(time.perf_counter() - t0, 1)
        vram = B.query_vram_mib()
        mem = B.query_ram_and_disk()
        print(f"READY in {load_s}s | VRAM={vram} MiB | RAM={mem}", flush=True)

        B.PORT = PORT
        B.URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
        txt, rsn, tok1, _, dt1 = B.call_llm(
            "deepseek-v41-flash",
            "Explain the difference between a B-tree and an LSM-tree in 100 words.",
            max_tokens=200,
            temp=0.0,
        )
        tps1 = round(tok1 / max(dt1, 0.01), 2)
        print(f"1-slot: {tok1} tok in {dt1:.1f}s = {tps1} tok/s", flush=True)
        print("Sample:", (txt or rsn)[:300], flush=True)

        ife = B.run_ifeval("deepseek-v41-flash")
        print(f"IFEval+JSON: {ife['passed']}/{ife['total']} ({ife['pct']}%)", flush=True)

        out = {
            "tag": "DeepSeek_V41_Flash_552B",
            "label": "RadiSalt CUDA · DeepSeek-V4.1-Flash-1214 (552B-A16B, NVMe stream)",
            "load_s": load_s,
            "vram_mib": vram,
            "memory": mem,
            "one_slot_tps": tps1,
            "one_slot_tok": tok1,
            "ifeval": ife,
        }
        (OUT_DIR / "DeepSeek_V41_Flash_smoke.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("DONE DeepSeek-V4.1-Flash smoke test!", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        fh.close()


if __name__ == "__main__":
    main()
