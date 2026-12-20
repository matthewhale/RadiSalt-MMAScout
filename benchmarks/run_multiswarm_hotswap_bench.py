#!/usr/bin/env python3
"""
Gen 6 Multi-Swarm Hot-Swap Stress Benchmark on Qwen4-35B-A3B (--kv nvfp4, --max-running 8, 24 GiB RAM KV pool).
Tests hot-swapping 3 distinct 8-bot swarms (Swarm A -> Swarm B -> Swarm C -> Swarm A Resume -> Swarm B Resume)
each with a unique ~7.5k-token shared repo prefix + per-bot task deltas, measuring:
  - Cold vs Hot-Swapped Resume TTFT (ms)
  - Exact Prefix Cache Hit % when a previous swarm swaps back in from Host RAM
  - Aggregate Decode (tok/s), Peak VRAM, and Free RAM (strictly >=10 GiB free!)
  - Theoretical & measured capacity matrix (Swarms x Bots in VRAM & RAM)
Live log: logs/multiswarm-hotswap.log (override with RADISALT_LOG_DIR / RADISALT_MODEL_DIR)
"""
import concurrent.futures, ctypes, json, os, subprocess, sys, time, urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BASALT_LATEST = os.environ.get("RADISALT_CUDA_DIR", str(REPO_ROOT / "engines" / "cuda"))
ENGINE_BIN = str(Path(BASALT_LATEST) / "bin" / ("basalt.exe" if os.name == "nt" else "basalt"))
MODEL_DIR = Path(os.environ.get("RADISALT_MODEL_DIR", str(REPO_ROOT / "models" / "local")))
LOG_DIR = Path(os.environ.get("RADISALT_LOG_DIR", str(REPO_ROOT / "logs")))
LOG_DIR.mkdir(parents=True, exist_ok=True)
PORT = 8096
LIVE_LOG = str(LOG_DIR / "multiswarm-hotswap.log")
SRV_LOG = str(LOG_DIR / "multiswarm-hotswap-server.log")
ALIAS = "qwen4-multiswarm-8"

class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]

def avail_ram_gib() -> float:
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / (1024 ** 3)

def log(msg: str):
    print(msg, flush=True)
    with open(LIVE_LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

def make_swarm_prefix(swarm_name: str, seed: int) -> str:
    return (
        f"You are an autonomous engineering bot in SWARM_{swarm_name} working on Project_{swarm_name}.\n"
        f"Shared immutable codebase snapshot for {swarm_name}:\n\n"
        + "\n".join(
            f"[{swarm_name}-File-{i:03d}] service={swarm_name}_svc_{i%12}, "
            f"port={8000 + seed*100 + i}, vram_page={i*32 + seed}, "
            f"checksum={(i*7919 + seed*104729) % 999983}, status={'ACTIVE' if i%3 else 'STANDBY'}."
            for i in range(115)
        )
        + f"\n\nFollow SWARM_{swarm_name} rules and answer concisely."
    )

SWARMS = {
    "ALPHA": make_swarm_prefix("ALPHA", 1),
    "BETA":  make_swarm_prefix("BETA", 2),
    "GAMMA": make_swarm_prefix("GAMMA", 3),
}

def send_bot(swarm_name: str, bot_id: int, extra_shared: str = ""):
    url = f"http://127.0.0.1:{PORT}/v1/chat/completions"
    sys_msg = SWARMS[swarm_name] + (("\n\n[SHARED BLACKBOARD UPDATE]\n" + extra_shared) if extra_shared else "")
    user_msg = f"Bot #{bot_id}: inspect {swarm_name}-File-{bot_id*5:03d} and report its port, vram_page, and checksum in 2 short sentences."
    payload = {
        "model": ALIAS,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.0,
        "max_tokens": 128,
        "reasoning_budget": 48,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first_t = None
    usage = {}
    chunks = 0
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            obj = json.loads(d)
            if obj.get("usage"):
                usage = obj["usage"]
            delta = ((obj.get("choices") or [{}])[0].get("delta")) or {}
            if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                chunks += 1
                if first_t is None:
                    first_t = time.perf_counter()
    t1 = time.perf_counter()
    ttft_ms = ((first_t or t1) - t0) * 1000.0
    ctok = usage.get("completion_tokens") or chunks
    ptok = usage.get("prompt_tokens") or 0
    return {"bot": bot_id, "ptok": ptok, "ctok": ctok, "ttft_ms": ttft_ms, "wall": t1 - t0}

def run_swarm_wave(label: str, swarm_name: str, n_bots: int = 8, extra_shared: str = ""):
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_bots) as ex:
        futs = [ex.submit(send_bot, swarm_name, b, extra_shared) for b in range(n_bots)]
        res = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    tot_tok = sum(r["ctok"] for r in res)
    ttfts = sorted(r["ttft_ms"] for r in res)
    pure_dec = max(wall - ttfts[0] / 1000.0, 1e-6)
    vram = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"], text=True).strip()
    log(f"[{label}] Swarm={swarm_name} ({n_bots} bots, ptok~{res[0]['ptok']}) | "
        f"TTFT: min={ttfts[0]:.0f}ms avg={sum(ttfts)/len(ttfts):.0f}ms max={ttfts[-1]:.0f}ms | "
        f"Tok={tot_tok} in {wall:.2f}s (E2E={tot_tok/wall:.1f} t/s, PureAgg={tot_tok/pure_dec:.1f} t/s) | "
        f"VRAM={vram} | FreeRAM={avail_ram_gib():.1f} GiB")

def main():
    Path(LIVE_LOG).write_text("=== MMAScout Gen 6: Multi-Swarm Hot-Swap Benchmark (3 Swarms x 8 Bots, 24 GiB RAM KV Pool) ===\n", encoding="utf-8")
    cmd = [
        sys.executable, "-m", "serve.server",
        "--engine-bin", ENGINE_BIN,
        "--model", str(MODEL_DIR / "Qwen4-35B-A3B-NVFP4-MMAScout.basalt"),
        "--host", "127.0.0.1", "--port", str(PORT), "--gpu", "0",
        "--max-context", "262144", "--max-running", "8", "--kv", "nvfp4", "--fit-max-tokens",
        "--checkpoint-pool-mib", "24576",
        "--vision", "off", "--resident-experts", "--ple-io", "direct",
        "--vram-reserve-mib", "800", "--ram-reserve-mib", "10240",
        "--alias", ALIAS,
    ]
    log("Launching 8-slot Multi-Swarm server (--kv nvfp4, --checkpoint-pool-mib 24576, --ram-reserve-mib 10240)...")
    t0 = time.perf_counter()
    log_fh = open(SRV_LOG, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=BASALT_LATEST, stdout=log_fh, stderr=subprocess.STDOUT)
    try:
        ready = False
        while time.perf_counter() - t0 < 240:
            if proc.poll() is not None:
                log_fh.close()
                log("Server exited early: " + Path(SRV_LOG).read_text(errors="replace")[-1200:])
                sys.exit(1)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=3) as r:
                    st = (((json.loads(r.read()).get("data") or [{}])[0].get("status") or {}).get("value")) or "ready"
                if st in ("loaded", "ready", "awake"):
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(1.5)
        if not ready:
            log("Timed out waiting for server")
            sys.exit(1)
        log(f"[READY] Load={time.perf_counter()-t0:.1f}s | FreeRAM={avail_ram_gib():.1f} GiB")

        # 1. Cold Swarm ALPHA (1-bot seed + 8-bot wave)
        wA = send_bot("ALPHA", 0)
        log(f"[SEED ALPHA Cold] ptok={wA['ptok']} TTFT={wA['ttft_ms']:.0f}ms")
        run_swarm_wave("WAVE 1: ALPHA HOT", "ALPHA", 8)

        # 2. Hot-Swap to Swarm BETA (different ~7.5k repo!)
        wB = send_bot("BETA", 0)
        log(f"[SEED BETA  Cold] ptok={wB['ptok']} TTFT={wB['ttft_ms']:.0f}ms")
        run_swarm_wave("WAVE 2: BETA  HOT", "BETA", 8)

        # 3. Hot-Swap to Swarm GAMMA (3rd distinct ~7.5k repo!)
        wG = send_bot("GAMMA", 0)
        log(f"[SEED GAMMA Cold] ptok={wG['ptok']} TTFT={wG['ttft_ms']:.0f}ms")
        run_swarm_wave("WAVE 3: GAMMA HOT", "GAMMA", 8)

        # 4. Hot-Swap BACK to Swarm ALPHA (with dynamically appended shared blackboard!)
        bb = "Bot #0 verified ALPHA-File-000 is ACTIVE and patched mutex lock in scout_store.cpp."
        run_swarm_wave("WAVE 4: ALPHA SWAP-BACK + APPEND", "ALPHA", 8, extra_shared=bb)

        # 5. Hot-Swap BACK to Swarm BETA!
        run_swarm_wave("WAVE 5: BETA  SWAP-BACK", "BETA", 8)

        # Parse cached prefix lines from server log
        srv_lines = [ln for ln in Path(SRV_LOG).read_text(errors="replace").splitlines() if " done " in ln]
        log("\n--- Server Prefix Cache Hit Breakdown (last 18 completions) ---")
        for ln in srv_lines[-18:]:
            log("  " + ln.strip())
        log("=== MULTI-SWARM HOT-SWAP BENCHMARK COMPLETE ===")
    finally:
        proc.terminate()
        try: proc.wait(timeout=8)
        except Exception: proc.kill()
        log_fh.close()

if __name__ == "__main__":
    main()
