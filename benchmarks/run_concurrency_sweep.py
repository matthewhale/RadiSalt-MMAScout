#!/usr/bin/env python3
"""
Gen 6 Concurrency Stress Sweep: 8-slot -> 16-slot -> 32-slot parallel burst on Qwen4-35B-A3B-NVFP4.basalt
Uses --kv nvfp4, --max-context 262144, --ram-reserve-mib 10240 (strictly leaves >=10 GiB RAM free!).
Logs live progress to logs/qwen4-concurrency-sweep.log (override with RADISALT_LOG_DIR / RADISALT_MODEL_DIR).
"""
import concurrent.futures, ctypes, json, os, subprocess, sys, time, urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BASALT_LATEST = os.environ.get("RADISALT_CUDA_DIR", str(REPO_ROOT / "engines" / "cuda"))
ENGINE_BIN = str(Path(BASALT_LATEST) / "bin" / ("basalt.exe" if os.name == "nt" else "basalt"))
MODEL_DIR = Path(os.environ.get("RADISALT_MODEL_DIR", str(REPO_ROOT / "models" / "local")))
LOG_DIR = Path(os.environ.get("RADISALT_LOG_DIR", str(REPO_ROOT / "logs")))
LOG_DIR.mkdir(parents=True, exist_ok=True)
PORT = 8095
SWEEP_LOG = str(LOG_DIR / "qwen4-concurrency-sweep.log")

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

SHARED_PREFIX = (
    "You are an expert systems engineer reviewing the Basalt-v0.9-MMAScout inference engine.\n"
    "Below is the architecture specification and telemetry log:\n\n"
    + "\n".join(
        f"[Module {i:03d}] Tiered KV page table entry #{i}: "
        f"vram_block={i*16}, ram_slab={i%64}, nvfp4_scale=1.0, swa_window=2048, "
        f"expert_route_freq={0.85 - (i%10)*0.05:.2f}, pcie_dma_stream={i%4}."
        for i in range(110)
    )
    + "\n\nAnswer the user's specific question concisely using the above context."
)

def make_prompt(i: int) -> str:
    m = i % 110
    return f"For Module {m:03d}, state its vram_block, ram_slab, and pcie_dma_stream, and explain in 2 short sentences how it maps to Tier 1/2."

def log(msg: str):
    print(msg, flush=True)
    with open(SWEEP_LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

def send_req(alias: str, idx: int, user_prompt: str):
    url = f"http://127.0.0.1:{PORT}/v1/chat/completions"
    payload = {
        "model": alias,
        "messages": [
            {"role": "system", "content": SHARED_PREFIX},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 192,
        "reasoning_budget": 64,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_t = None
    usage = {}
    fin = "unknown"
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
            ch = (obj.get("choices") or [{}])[0]
            if ch.get("finish_reason"):
                fin = ch["finish_reason"]
            delta = ch.get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                chunks += 1
                if first_t is None:
                    first_t = time.perf_counter()
    t1 = time.perf_counter()
    ttft_ms = ((first_t or t1) - t0) * 1000.0
    dec_s = max(t1 - (first_t or t1), 1e-6)
    ctok = usage.get("completion_tokens") or chunks
    ptok = usage.get("prompt_tokens") or 0
    return {"slot": idx, "ptok": ptok, "ctok": ctok, "ttft_ms": ttft_ms, "dec_s": dec_s, "tps": max(ctok - 1, 1) / dec_s, "wall": t1 - t0, "fin": fin}

def run_tier(n_slots: int):
    alias = f"qwen4-conc-{n_slots}"
    srv_log = str(LOG_DIR / f"qwen4-conc-{n_slots}-server.log")
    cmd = [
        sys.executable, "-m", "serve.server",
        "--engine-bin", ENGINE_BIN,
        "--model", str(MODEL_DIR / "Qwen4-35B-A3B-NVFP4-MMAScout.basalt"),
        "--host", "127.0.0.1", "--port", str(PORT), "--gpu", "0",
        "--max-context", "262144", "--max-running", str(n_slots), "--kv", "nvfp4", "--fit-max-tokens",
        "--checkpoint-pool-mib", "16384",
        "--vision", "off", "--resident-experts", "--ple-io", "direct",
        "--vram-reserve-mib", "800", "--ram-reserve-mib", "10240",
        "--alias", alias,
    ]
    log(f"\n================ TESTING CONCURRENCY: {n_slots} PARALLEL SLOTS (ram-reserve=10 GiB) ================")
    t0 = time.perf_counter()
    log_fh = open(srv_log, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=BASALT_LATEST, stdout=log_fh, stderr=subprocess.STDOUT)
    try:
        ready = False
        while time.perf_counter() - t0 < 240:
            if proc.poll() is not None:
                log_fh.close()
                tail = Path(srv_log).read_text(errors="replace")[-1200:]
                log(f"[FAIL {n_slots}-slot] serve.server exited with code {proc.returncode}:\n{tail}")
                return False
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=3) as r:
                    body = json.loads(r.read())
                st = (((body.get("data") or [{}])[0].get("status") or {}).get("value")) or "ready"
                if st in ("loaded", "ready", "awake"):
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(1.5)
        if not ready:
            log(f"[FAIL {n_slots}-slot] Timed out waiting for server")
            return False
        load_s = time.perf_counter() - t0
        vram = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"], text=True).strip()
        free_ram = avail_ram_gib()
        # Extract kv ceiling line from server log
        kv_line = ""
        for ln in Path(srv_log).read_text(errors="replace").splitlines():
            if "[server] kv " in ln or "[server] slots " in ln:
                kv_line += " | " + ln.strip()
        log(f"[READY {n_slots}-slot] Load={load_s:.1f}s | VRAM={vram} | FreeRAM={free_ram:.1f} GiB{kv_line}")

        # Warmup 1 slot to populate shared 7.5k prefix
        w = send_req(alias, 0, make_prompt(0))
        log(f"  [Warmup 1-slot] ptok={w['ptok']} ctok={w['ctok']} | Cold TTFT={w['ttft_ms']:.0f}ms | {w['tps']:.1f} t/s")

        # Fire N_SLOTS parallel requests simultaneously!
        t_b0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_slots) as ex:
            futs = [ex.submit(send_req, alias, i, make_prompt(i)) for i in range(n_slots)]
            res = [f.result() for f in futs]
        t_wall = time.perf_counter() - t_b0
        free_ram_post = avail_ram_gib()
        vram_post = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"], text=True).strip()

        tot_ctok = sum(r["ctok"] for r in res)
        e2e_tps = tot_ctok / max(t_wall, 1e-6)
        ttfts = sorted(r["ttft_ms"] for r in res)
        avg_ttft = sum(ttfts) / len(ttfts)
        p95_ttft = ttfts[int(0.95 * (len(ttfts) - 1))]
        avg_slot_tps = sum(r["tps"] for r in res) / len(res)
        # Pure decode window = wall - min(ttft)
        pure_dec_s = max(t_wall - (ttfts[0] / 1000.0), 1e-6)
        pure_agg_tps = tot_ctok / pure_dec_s

        log(f"[RESULT {n_slots}-SLOT] Total={tot_ctok} tok in {t_wall:.2f}s | E2E={e2e_tps:.1f} t/s | PureAggDecode={pure_agg_tps:.1f} t/s | AvgSlot={avg_slot_tps:.1f} t/s")
        log(f"  TTFT: min={ttfts[0]:.0f}ms avg={avg_ttft:.0f}ms p95={p95_ttft:.0f}ms max={ttfts[-1]:.0f}ms | PeakVRAM={vram_post} | FreeRAM={free_ram_post:.1f} GiB")
        return True
    finally:
        proc.terminate()
        try: proc.wait(timeout=8)
        except Exception: proc.kill()
        log_fh.close()
        time.sleep(2.0)

def main():
    Path(SWEEP_LOG).write_text("=== Basalt-v0.9-MMAScout Concurrency Stress Sweep (8 -> 16 -> 32 slots, >=10 GiB RAM free) ===\n", encoding="utf-8")
    for n in (8, 16, 32):
        ok = run_tier(n)
        if not ok:
            log(f"Stopping sweep at {n} slots (hit limit).")
            break
    log("\n=== CONCURRENCY SWEEP COMPLETE ===")

if __name__ == "__main__":
    main()
