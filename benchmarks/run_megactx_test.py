"""Live 1-slot Mega-Context Needle-in-a-Haystack & Speed Test (1M, 2M, 4M)
on Qwen4-35B-A3B (Single RTX 5060 Ti 16 GB, --kv nvfp4, --max-running 1).
"""
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

PY = r"E:\Tools\basalt\basalt-v0.7.0-windows-x64\.venv\Scripts\python.exe"
ENGINE = r"E:\Projects\InferenceWork\basalt-latest\bin\basalt.exe"
SERVE_CWD = r"C:\Projects\RadiSalt-MMAScout\engines\cuda"
OUT_DIR = Path(r"C:\Projects\RadiSalt-MMAScout\benchmarks\results")
PORT = 8095
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"

PACK_NVFP4_MX8 = r"E:\Models\basalt\Qwen4-35B-A3B-NVFP4-MX8-MMAScout.basalt"
PACK_IQ1S_2L = r"E:\Models\basalt\Qwen4-35B-A3B-UD-IQ1_S-MX8-Bookends.basalt"

TIERS = [
    {
        "tag": "2M",
        "ctx": 2097152,
        "rope_flags": ["--rope-scaling", "yarn", "--rope-scale", "2.0", "--yarn-orig-ctx", "1048576", "--fit-max-tokens"],
        "targets_k": [1100, 1250, 1500, 1900],
    },
]

FILLER_SENTENCE = (
    "The telemetry archive records routine atmospheric pressure readings, coastal tide intervals, "
    "harbor buoy drift vectors, and municipal grid load balances across regional monitoring stations. "
)


def query_vram_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def unload_8081():
    for _ in range(30):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8081/health", timeout=5) as r:
                h = json.loads(r.read().decode("utf-8"))
            if h.get("loading"):
                time.sleep(3)
                continue
            if h.get("loaded"):
                req = urllib.request.Request(
                    "http://127.0.0.1:8081/v1/unload",
                    data=json.dumps({"model": "qwen4-35b-a3b-nvfp4-mx8-mmascout"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                urllib.request.urlopen(req, timeout=30).read()
                time.sleep(4)
                continue
            vram = query_vram_mib() or 0
            if vram < 2500:
                print(f"8081 unloaded cleanly (GPU used={vram} MiB)", flush=True)
                return
            time.sleep(2)
        except Exception:
            return


def start_server(pack_path, alias, ctx, rope_flags):
    cmd = [
        PY, "-m", "serve.server",
        "--engine-bin", ENGINE,
        "--model", pack_path,
        "--alias", alias,
        "--port", str(PORT),
        "--max-context", str(ctx),
        "--kv", "nvfp4",
        "--max-running", "1",
        "--max-payload-mib", "64",
        *rope_flags,
    ]
    log_path = OUT_DIR / f"megactx_{alias}.log"
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=SERVE_CWD, stdout=log_f, stderr=subprocess.STDOUT)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 600:
        if proc.poll() is not None:
            log_f.close()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
            return None, None, round(time.perf_counter() - t0, 1), tail
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    data = json.loads(r.read().decode("utf-8"))
                    if data.get("loaded") is True:
                        return proc, log_f, round(time.perf_counter() - t0, 1), None
                    # Check if engine already failed inside serve.server
                    log_txt = log_path.read_text(encoding="utf-8", errors="replace")
                    if "no VRAM is left" in log_txt or "fatal" in log_txt.lower():
                        stop_server(proc, log_f)
                        return None, None, round(time.perf_counter() - t0, 1), log_txt[-1200:]
        except Exception:
            pass
        time.sleep(2)
    stop_server(proc, log_f)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
    return None, None, 600.0, f"TIMEOUT: {tail}"


def stop_server(proc, log_f):
    if proc is None:
        return
    try:
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass
    try:
        log_f.close()
    except Exception:
        pass
    time.sleep(3)


def run_needle(alias, target_k_tokens, needle_code):
    # Measured exact 28.0 tokens per FILLER_SENTENCE on Qwen4 tokenizer
    n_reps = int((target_k_tokens * 1000) / 28.0)
    half = n_reps // 2
    needle = f"\n\n[PRIORITY RECORD] The secret orbital calibration key is {needle_code}.\n\n"
    prompt = (
        "Read the following long telemetry archive carefully and answer the question at the end.\n\n"
        + (FILLER_SENTENCE * half)
        + needle
        + (FILLER_SENTENCE * (n_reps - half))
        + "\n\nQuestion: What is the exact secret orbital calibration key mentioned in the [PRIORITY RECORD]? "
        "Reply with ONLY the key."
    )
    body = {
        "model": alias,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 256,
        "temperature": 0.0,
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=1800) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {err_body[:400]}") from e
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    u = data.get("usage", {})
    ptok = u.get("prompt_tokens", 0)
    ctok = u.get("completion_tokens", 0)
    timings = data.get("timings") or {}
    ok = needle_code in content or needle_code in reasoning
    eff_prefill = round(ptok / dt, 1) if dt > 0 else 0.0
    return {
        "target_k": target_k_tokens,
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "wall_s": round(dt, 2),
        "eff_prefill_tps": eff_prefill,
        "prompt_tps": round(timings.get("prompt_per_second", 0.0), 1) if timings else None,
        "decode_tps": round(timings.get("predicted_per_second", 0.0), 1) if timings else None,
        "needle": needle_code,
        "answer": content[:200],
        "ok": ok,
        "vram_mib": query_vram_mib(),
    }


def main():
    unload_8081()
    results = []
    for pack_label, pack_path in [("NVFP4_MX8", PACK_NVFP4_MX8)]:
        for tier in TIERS:
            alias = f"{pack_label}_{tier['tag']}"
            print(f"\n=== Testing {alias} (--max-context {tier['ctx']}, 1 slot, --kv nvfp4) ===", flush=True)
            proc, log_f, load_s, err = start_server(pack_path, alias, tier["ctx"], tier["rope_flags"])
            if err is not None:
                print(f"  BOOT FAILED on {pack_label} ({load_s}s): {err[-300:]}", flush=True)
                # Fallback try on smaller IQ1_S + 2L MX8 pack if NVFP4_MX8 OOMed!
                alias2 = f"IQ1S_2L_{tier['tag']}"
                print(f"  Trying smaller pack {alias2}...", flush=True)
                proc, log_f, load_s2, err2 = start_server(PACK_IQ1S_2L, alias2, tier["ctx"], tier["rope_flags"])
                if err2 is not None:
                    print(f"  BOOT FAILED on {alias2} ({load_s2}s): {err2[-300:]}", flush=True)
                    results.append({"tier": tier["tag"], "ctx": tier["ctx"], "booted": False, "error": err[-400:], "iq1s_error": err2[-400:]})
                    continue
                used_pack = "IQ1S_2L"
                alias = alias2
                load_s = load_s2
            else:
                used_pack = pack_label

            try:
                vram = query_vram_mib()
                print(f"  BOOTED {alias} in {load_s}s | VRAM={vram} MiB", flush=True)
                needles = []
                for idx, tk in enumerate(tier["targets_k"]):
                    code = f"RADISALT-{tier['tag']}-{tk}K-{731 + idx*111}"
                    print(f"  Running ~{tk}K needle ({code})...", flush=True)
                    try:
                        nr = run_needle(alias, tk, code)
                        needles.append(nr)
                        print(
                            f"    -> {'PASS' if nr['ok'] else 'FAIL'} | prompt={nr['prompt_tokens']:,} tok | "
                            f"wall={nr['wall_s']}s | eff_pp={nr['eff_prefill_tps']} t/s | "
                            f"tg={nr['decode_tps']} t/s | VRAM={nr['vram_mib']} MiB | ans={nr['answer']!r}",
                            flush=True,
                        )
                    except Exception as e:
                        print(f"    -> ERROR at {tk}K: {e}", flush=True)
                        needles.append({"target_k": tk, "ok": False, "error": str(e)})
                        if "exceeds the context the KV pool has room for" in str(e):
                            break
                results.append({
                    "tier": tier["tag"],
                    "ctx": tier["ctx"],
                    "pack": used_pack,
                    "booted": True,
                    "load_s": load_s,
                    "boot_vram_mib": vram,
                    "needles": needles,
                })
            finally:
                stop_server(proc, log_f)

            (OUT_DIR / "qwen4_2m_single_slot.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== MEGA-CONTEXT SWEEP COMPLETE ===", flush=True)
    for r in results:
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
