"""Run official Terminal-Bench 2.0 in Docker via Harbor (`terminus-2` agent)
against a local RadiSalt CUDA (basalt.exe) server.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_bookend_sweep as B  # noqa: E402

RESULTS_DIR = Path(r"C:\Projects\RadiSalt-MMAScout\benchmarks\results")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--tag", default="mistral5-iq2xs-2l")
    ap.add_argument("--dataset", default="terminal-bench@2.0")
    ap.add_argument("--n-tasks", type=int, default=10)
    ap.add_argument("--n-concurrent", type=int, default=4)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--vram-reserve", type=int, default=350)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--timeout-multiplier", type=float, default=3.0)
    args = ap.parse_args()

    cfg_path = RESULTS_DIR / f"tb_{args.tag}_serve.json"
    log_path = RESULTS_DIR / f"tb_{args.tag}_serve.log"
    jobs_dir = RESULTS_DIR / "harbor_tb"
    jobs_dir.mkdir(parents=True, exist_ok=True)

    cfg = {
        "version": 2,
        "server": {"host": "127.0.0.1", "port": args.port},
        "engine": {"gpu": 0, "vision": "off", "vram-reserve-mib": args.vram_reserve, "ram-reserve-mib": 0},
        "models": [{"model": args.pack, "alias": args.tag, "max-context": 131072, "max-running": args.n_concurrent, "kv": "int8"}],
    }
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [B.PY, "-m", "serve.server", "--engine-bin", B.ENGINE, "--config", str(cfg_path)],
        cwd=B.SERVE_CWD,
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    try:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 240:
            try:
                d = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{args.port}/v1/models", timeout=2).read())
                if any(m.get("id") == args.tag and m.get("status", {}).get("value") == "loaded" for m in d.get("data", [])):
                    break
            except Exception:
                pass
            time.sleep(1.5)
        print(f"[{args.tag}] Loaded in {time.perf_counter()-t0:.1f}s | VRAM={B.query_vram_mib()} MiB", flush=True)

        env = os.environ.copy()
        env["OPENAI_API_KEY"] = "local-mmascout"
        env["OPENAI_API_BASE"] = f"http://127.0.0.1:{args.port}/v1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"

        cmd = [
            "harbor", "run",
            "-d", args.dataset,
            "-l", str(args.n_tasks),
            "-n", str(args.n_concurrent),
            "-a", "terminus-2",
            "-m", f"openai/{args.tag}",
            "--ak", f"api_base=http://127.0.0.1:{args.port}/v1",
            "--ak", f"reasoning_effort={args.effort}",
            "--ak", "temperature=1.0",
            "--timeout-multiplier", str(args.timeout_multiplier),
            "--job-name", f"tb20_{args.tag}_{args.effort}_{args.n_tasks}t",
            "-o", str(jobs_dir),
            "-y",
        ]
        print("Running:", " ".join(cmd), flush=True)
        r = subprocess.run(cmd, env=env)
        print(f"Harbor exited with code {r.returncode}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        log_f.close()


if __name__ == "__main__":
    main()
