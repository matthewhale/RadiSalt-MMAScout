#!/usr/bin/env python3
# Copyright (c) 2026 FlopSter Studios (borrowllm.com). All rights reserved.
# MMAScout — Proprietary pre-release; planned future open-source release by FlopSter Studios.
"""
MMAScout Multi-Model / Multi-Context / Multi-Bot Reddit Frontier One-Shot Harness
=================================================================================
Runs real 2026 r/LocalLLaMA & r/LocalLLM frontier one-shot prompts across:
  - Different model sizes (Qwen4-35B-A3B NVFP4, DeepSeek-V4.1-Flash 552B-A16B, or any OpenAI endpoint)
  - Different context lengths (8192, 32768, 131072, 262144)
  - Different numbers of parallel bots (1, 4, 8, 16, 32)
  - Two orchestration modes:
      * `race`  : Best-of-N parallel one-shot race (N bots run concurrently over shared prefix KV cache;
                  every bot's HTML/code artifact is saved & auto-scored; fastest & highest-scoring win!)
      * `swarm` : Multi-bot divide-and-conquer (Architect -> Parallel Module Builders -> Integrator)

Outputs:
  - Playable HTML/code artifacts per bot under `runs/<run_id>/<prompt>/<model>_ctx<C>_bots<N>/`
  - `results.jsonl` (machine-readable telemetry for every cell in the matrix)
  - `REPORT.md` (side-by-side comparison vs original Reddit frontier timings & tok/s)

Example usage:
  python run_oneshot_harness.py --models qwen4-35b --contexts 32768,262144 --bots 1,4,8 --prompts tetris-flashy,horsey-3d --mode race
  python run_oneshot_harness.py --models qwen4-35b,deepseek-552b --contexts 131072 --bots 1 --prompts galaga-html5 --mode race
  python run_oneshot_harness.py --models qwen4-35b --contexts 262144 --bots 4 --prompts cyberpunk-brick-breaker --mode swarm
  python run_oneshot_harness.py --list
"""
import argparse, concurrent.futures, ctypes, datetime, json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
PROMPTS_FILE = HERE / "reddit_oneshots.json"
BASALT_LATEST = os.environ.get("RADISALT_CUDA_DIR", str(REPO_ROOT / "engines" / "cuda"))
ENGINE_BIN = str(Path(BASALT_LATEST) / "bin" / ("basalt.exe" if os.name == "nt" else "basalt"))
MODEL_DIR = Path(os.environ.get("RADISALT_MODEL_DIR", str(REPO_ROOT / "models" / "local")))

MODEL_REGISTRY = {
    "qwen4-35b": {
        "label": "Qwen4-35B-A3B NVFP4 (MMAScout)",
        "path": str(MODEL_DIR / "Qwen4-35B-A3B-NVFP4-MMAScout.basalt"),
        "kv_default": "nvfp4",
        "extra_flags": ["--vision", "off", "--resident-experts", "--ple-io", "direct", "--vram-reserve-mib", "800"],
        "checkpoint_pool_mib": 16384,
        "stall_seconds": 180,
    },
    "deepseek-552b": {
        "label": "DeepSeek-V4.1-Flash-1214 552B-A16B (MMAScout)",
        "path": str(MODEL_DIR / "DeepSeek-V4.1-Flash-1214-01.basalt"),
        "kv_default": "fp8",
        "extra_flags": ["--spec", "0", "--vision", "off", "--ple-io", "direct"],
        "checkpoint_pool_mib": 4096,
        "stall_seconds": 300,
    },
}

SHARED_SYSTEM_PROMPT = (
    "You are an elite graphics, game, and systems engineer participating in a one-shot coding benchmark. "
    "Produce complete, self-contained, immediately runnable code with zero placeholders, zero ellipses (...), "
    "and clean visual polish. Always wrap the final single-file artifact in a single fenced ```html ... ``` block."
)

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

def gpu_vram_str() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
            text=True, timeout=5,
        ).strip()
    except Exception:
        return "n/a"

def extract_html(text: str) -> str:
    blocks = re.findall(r"```(?:html|HTML)?\s*(.*?)```", text, re.S)
    for b in reversed(blocks):
        if "<html" in b.lower() or "<!doctype" in b.lower() or "<canvas" in b.lower():
            return b.strip()
    if blocks:
        return blocks[-1].strip()
    m = re.search(r"(<!DOCTYPE html.*</html>|<html.*</html>)", text, re.S | re.I)
    return m.group(1).strip() if m else text.strip()

def score_artifact(html: str, checks: list[str]) -> dict:
    low = html.lower()
    hits = [c for c in checks if c.lower() in low]
    has_script = "<script" in low and "</script>" in low
    has_style = "<style" in low or "style=" in low
    has_closing = "</html>" in low
    no_ellipsis = "..." not in html and "todo" not in low
    lines = len(html.splitlines())
    chars = len(html)
    # 0-100 structural score
    score = 0
    score += int(50 * (len(hits) / max(len(checks), 1)))
    score += 15 if has_script else 0
    score += 10 if has_style else 0
    score += 15 if has_closing else 0
    score += 10 if (no_ellipsis and lines >= 80) else (5 if lines >= 40 else 0)
    return {
        "score": score,
        "checks_passed": f"{len(hits)}/{len(checks)}",
        "lines": lines,
        "chars": chars,
        "complete_html": has_closing and has_script,
    }

def chat_stream(port: int, alias: str, messages: list[dict], max_tokens: int,
                temperature: float, reasoning_budget: int, timeout_s: int = 1200) -> dict:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = {
        "model": alias,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_budget >= 0:
        payload["reasoning_budget"] = reasoning_budget
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_t = None
    content, reasoning = [], []
    usage = {}
    fin = "unknown"
    chunks = 0
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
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
            c = delta.get("content") or ""
            r = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if c or r:
                chunks += 1
                if first_t is None:
                    first_t = time.perf_counter()
                if c:
                    content.append(c)
                if r:
                    reasoning.append(r)
    t1 = time.perf_counter()
    ctok = usage.get("completion_tokens") or chunks
    ptok = usage.get("prompt_tokens") or 0
    ttft_ms = ((first_t or t1) - t0) * 1000.0
    dec_s = max(t1 - (first_t or t1), 1e-6)
    return {
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "ptok": ptok,
        "ctok": ctok,
        "ttft_ms": ttft_ms,
        "dec_s": dec_s,
        "wall_s": t1 - t0,
        "tps": max(ctok - 1, 1) / dec_s,
        "fin": fin,
    }

def start_server(model_key: str, ctx: int, n_bots: int, port: int, ram_reserve_mib: int,
                 kv_override: str | None, srv_log: Path):
    spec = MODEL_REGISTRY[model_key]
    kv = kv_override or spec["kv_default"]
    alias = f"{model_key}-ctx{ctx}-b{n_bots}"
    cmd = [
        sys.executable, "-m", "serve.server",
        "--engine-bin", ENGINE_BIN,
        "--model", spec["path"],
        "--host", "127.0.0.1", "--port", str(port), "--gpu", "0",
        "--max-context", str(ctx),
        "--max-running", str(max(n_bots, 1)),
        "--kv", kv,
        "--fit-max-tokens",
        "--checkpoint-pool-mib", str(spec["checkpoint_pool_mib"]),
        "--ram-reserve-mib", str(ram_reserve_mib),
        "--stall-seconds", str(spec["stall_seconds"]),
        "--request-lines",
        "--alias", alias,
        *spec["extra_flags"],
    ]
    t0 = time.perf_counter()
    fh = open(srv_log, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=BASALT_LATEST, stdout=fh, stderr=subprocess.STDOUT)
    while time.perf_counter() - t0 < 300:
        if proc.poll() is not None:
            fh.close()
            tail = srv_log.read_text(errors="replace")[-1200:]
            raise RuntimeError(f"Server exited ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
                body = json.loads(r.read())
            st = (((body.get("data") or [{}])[0].get("status") or {}).get("value")) or "ready"
            if st in ("loaded", "ready", "awake"):
                return proc, fh, alias, time.perf_counter() - t0
        except Exception:
            pass
        time.sleep(1.5)
    proc.terminate()
    fh.close()
    raise TimeoutError("Timed out waiting for MMAScout server")

def run_race(port: int, alias: str, item: dict, n_bots: int, out_dir: Path,
             max_tokens: int, reasoning_budget: int, base_temp: float) -> dict:
    """Best-of-N parallel one-shot race sharing the system+prompt prefix KV cache."""
    t_wall0 = time.perf_counter()
    # Slight temperature spread for multi-bot diversity (bot 0 = greedy/low temp)
    def one_bot(bot_idx: int):
        temp = 0.0 if (bot_idx == 0 and n_bots == 1) else round(min(base_temp + 0.05 * (bot_idx % 6), 0.9), 2)
        style_hint = "" if bot_idx == 0 else f"\n[Variant #{bot_idx}: prioritize rock-solid physics, crisp visuals, and zero runtime errors.]"
        msgs = [
            {"role": "system", "content": SHARED_SYSTEM_PROMPT},
            {"role": "user", "content": item["prompt"] + style_hint},
        ]
        res = chat_stream(port, alias, msgs, max_tokens=max_tokens, temperature=temp, reasoning_budget=reasoning_budget)
        html = extract_html(res["content"])
        sc = score_artifact(html, item["checks"])
        art_path = out_dir / f"bot_{bot_idx:02d}.{item['artifact_ext']}"
        art_path.write_text(html, encoding="utf-8")
        return {"bot": bot_idx, "temp": temp, "artifact": str(art_path), **sc, **{k: res[k] for k in ("ptok", "ctok", "ttft_ms", "dec_s", "wall_s", "tps", "fin")}}

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_bots) as ex:
        bots = list(ex.map(one_bot, range(n_bots)))
    wall_s = time.perf_counter() - t_wall0
    tot_ctok = sum(b["ctok"] for b in bots)
    agg_tps = tot_ctok / max(wall_s, 1e-6)
    best = max(bots, key=lambda b: (b["score"], b["lines"]))
    return {
        "mode": "race",
        "wall_s": round(wall_s, 2),
        "total_ctok": tot_ctok,
        "agg_tps": round(agg_tps, 2),
        "mean_bot_tps": round(sum(b["tps"] for b in bots) / len(bots), 2),
        "mean_ttft_ms": round(sum(b["ttft_ms"] for b in bots) / len(bots), 1),
        "best_bot": best["bot"],
        "best_score": best["score"],
        "best_checks": best["checks_passed"],
        "best_lines": best["lines"],
        "best_artifact": best["artifact"],
        "bots": bots,
    }

def run_swarm(port: int, alias: str, item: dict, n_bots: int, out_dir: Path,
              max_tokens: int, reasoning_budget: int, base_temp: float) -> dict:
    """Multi-bot divide-and-conquer: Architect -> Parallel Specialists -> Integrator."""
    t_wall0 = time.perf_counter()
    tot_ctok = 0

    # Phase 1: Architect designs exact module contracts (1 bot)
    arch_msgs = [
        {"role": "system", "content": SHARED_SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"TASK: {item['prompt']}\n\n"
            "Act as Lead Architect. Output a concise (<400 words) technical blueprint defining:\n"
            "1. Canvas/Renderer & CSS layout\n2. Core Game/Sim State & Physics Loop\n"
            "3. Visual Effects, Audio (WebAudio), & HUD/Restart flow.\n"
            "Do NOT write full code yet — only the clean interface contract."
        )},
    ]
    arch = chat_stream(port, alias, arch_msgs, max_tokens=1024, temperature=0.2, reasoning_budget=min(reasoning_budget, 256) if reasoning_budget >= 0 else 256)
    tot_ctok += arch["ctok"]
    blueprint = arch["content"]
    (out_dir / "phase1_architect.md").write_text(blueprint, encoding="utf-8")

    # Phase 2: Parallel specialist bots build independent subsystems sharing the exact blueprint prefix
    roles = [
        ("Visuals & Procedural Assets", "Write the complete CSS styling, procedural geometry/sprite/starfield rendering helpers, and particle FX module."),
        ("Physics, AI & Core Loop", "Write the complete game state, entity physics, collision detection, enemy/animation loop, and scoring logic."),
        ("Audio, Controls & UI Flow", "Write the procedural WebAudio synthesizer SFX, keyboard/mouse input handler, title/HUD/game-over/restart state machine."),
    ]
    n_spec = max(1, min(n_bots, len(roles)))
    def build_module(idx: int):
        role_name, role_instr = roles[idx % len(roles)]
        msgs = [
            {"role": "system", "content": SHARED_SYSTEM_PROMPT},
            {"role": "user", "content": f"ORIGINAL TASK:\n{item['prompt']}\n\nARCHITECT BLUEPRINT:\n{blueprint}\n\nYOUR ROLE ({role_name}):\n{role_instr}\nKeep it concise, clean, and ready to drop into one HTML file."},
        ]
        r = chat_stream(port, alias, msgs, max_tokens=max_tokens // 2, temperature=base_temp, reasoning_budget=min(reasoning_budget, 256) if reasoning_budget >= 0 else 256)
        (out_dir / f"phase2_specialist_{idx}_{role_name.split()[0].lower()}.md").write_text(r["content"], encoding="utf-8")
        return role_name, r

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_spec) as ex:
        specs = list(ex.map(build_module, range(n_spec)))
    tot_ctok += sum(r["ctok"] for _, r in specs)

    # Phase 3: Integrator assembles final single self-contained HTML file
    combined = "\n\n".join(f"### MODULE: {name}\n{r['content']}" for name, r in specs)
    integ_msgs = [
        {"role": "system", "content": SHARED_SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"ORIGINAL TASK:\n{item['prompt']}\n\n"
            f"Integrate the specialist modules below into ONE polished, bug-free, self-contained HTML file with zero placeholders:\n\n{combined}"
        )},
    ]
    integ = chat_stream(port, alias, integ_msgs, max_tokens=max_tokens, temperature=0.1, reasoning_budget=reasoning_budget)
    tot_ctok += integ["ctok"]
    html = extract_html(integ["content"])
    sc = score_artifact(html, item["checks"])
    art_path = out_dir / f"swarm_final.{item['artifact_ext']}"
    art_path.write_text(html, encoding="utf-8")

    wall_s = time.perf_counter() - t_wall0
    return {
        "mode": "swarm",
        "wall_s": round(wall_s, 2),
        "total_ctok": tot_ctok,
        "agg_tps": round(tot_ctok / max(wall_s, 1e-6), 2),
        "mean_bot_tps": round(integ["tps"], 2),
        "mean_ttft_ms": round(integ["ttft_ms"], 1),
        "best_bot": 0,
        "best_score": sc["score"],
        "best_checks": sc["checks_passed"],
        "best_lines": sc["lines"],
        "best_artifact": str(art_path),
        "phases": {
            "architect_s": round(arch["wall_s"], 2),
            "specialists_parallel_s": round(max(r["wall_s"] for _, r in specs), 2),
            "integrator_s": round(integ["wall_s"], 2),
        },
    }

def write_markdown_report(run_dir: Path, records: list[dict], prompts_by_id: dict):
    lines = [
        "# MMAScout Multi-Model / Multi-Context / Multi-Bot Reddit One-Shot Report",
        f"- **Copyright:** © 2026 FlopSter Studios (`borrowllm.com`) · All rights reserved",
        f"- **Generated:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Runs completed:** {len(records)}",
        "",
        "## Side-by-Side Comparison vs Original Reddit Frontier Posts",
        "",
        "| Prompt | Model | Ctx | Bots | Mode | Our Wall | Reddit Baseline Wall | Speedup | Agg tok/s | Score | Lines | Artifact |",
        "| --- | --- | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in records:
        item = prompts_by_id[r["prompt_id"]]
        base = item["reddit_baselines"][0]
        speedup = base["wall_seconds"] / max(r["wall_s"], 0.1)
        lines.append(
            f"| [{item['id']}]({item['url']}) | `{r['model']}` | `{r['ctx']//1024}k` | `{r.get('n_bots', len(r.get('bots', [])))}` | `{r['mode']}` "
            f"| **{r['wall_s']:.1f}s** | {base['wall_human']} ({base['model']}) | **{speedup:.1f}×** "
            f"| **{r['agg_tps']:.1f} t/s** | **{r['best_score']}/100** ({r['best_checks']}) | {r['best_lines']} | `{Path(r['best_artifact']).name}` |"
        )
    (run_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

def main():
    ap = argparse.ArgumentParser(description="MMAScout Reddit Frontier One-Shot Harness")
    ap.add_argument("--list", action="store_true", help="List available Reddit one-shot prompts and model profiles")
    ap.add_argument("--models", default="qwen4-35b", help="Comma-separated model keys (e.g. qwen4-35b,deepseek-552b)")
    ap.add_argument("--contexts", default="32768", help="Comma-separated context sizes (e.g. 32768,131072,262144)")
    ap.add_argument("--bots", default="1,4", help="Comma-separated parallel bot counts (e.g. 1,4,8,16)")
    ap.add_argument("--prompts", default="tetris-flashy", help="Comma-separated prompt IDs or 'all'")
    ap.add_argument("--mode", choices=["race", "swarm"], default="race", help="race = Best-of-N parallel one-shot; swarm = Architect->Specialists->Integrator")
    ap.add_argument("--max-tokens", type=int, default=8192, help="Max completion tokens per bot")
    ap.add_argument("--reasoning-budget", type=int, default=1024, help="Thinking budget per bot (-1 = uncapped, 0 = off)")
    ap.add_argument("--temp", type=float, default=0.35, help="Base sampling temperature")
    ap.add_argument("--kv", default=None, help="Override KV quant (nvfp4, int8, fp8, fp16)")
    ap.add_argument("--ram-reserve-mib", type=int, default=10240, help="System RAM floor left free for OS (default 10 GiB)")
    ap.add_argument("--port", type=int, default=8097, help="Local server port")
    args = ap.parse_args()

    prompts = json.loads(PROMPTS_FILE.read_text(encoding="utf-8"))
    prompts_by_id = {p["id"]: p for p in prompts}

    if args.list:
        print("=== Available Reddit One-Shot Prompts ===")
        for p in prompts:
            b = p["reddit_baselines"][0]
            print(f"  {p['id']:24s} | {p['subreddit']} ({p['date']}) | {b['wall_human']:18s} @ {b['tps']} t/s | {p['title']}")
        print("\n=== Available Model Profiles ===")
        for k, v in MODEL_REGISTRY.items():
            print(f"  {k:16s} | {v['label']} | default KV={v['kv_default']}")
        return

    sel_models = [m.strip() for m in args.models.split(",") if m.strip()]
    sel_ctxs = [int(c.strip()) for c in args.contexts.split(",") if c.strip()]
    sel_bots = [int(b.strip()) for b in args.bots.split(",") if b.strip()]
    sel_prompts = list(prompts_by_id.keys()) if args.prompts == "all" else [p.strip() for p in args.prompts.split(",") if p.strip()]

    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = HERE / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = run_dir / "results.jsonl"
    records = []

    print(f"=== MMAScout Reddit One-Shot Harness | Run ID: {run_id} ===")
    print(f"Matrix: models={sel_models} x contexts={sel_ctxs} x bots={sel_bots} x prompts={sel_prompts} | mode={args.mode}")

    for m_key in sel_models:
        for ctx in sel_ctxs:
            for n_bots in sel_bots:
                srv_log = run_dir / f"server_{m_key}_ctx{ctx}_b{n_bots}.log"
                print(f"\n[BOOT] {m_key} | ctx={ctx} | bots={n_bots} | ram_reserve={args.ram_reserve_mib} MiB ...")
                proc, fh, alias, load_s = start_server(m_key, ctx, n_bots, args.port, args.ram_reserve_mib, args.kv, srv_log)
                try:
                    vram = gpu_vram_str()
                    ram_free = round(avail_ram_gib(), 2)
                    print(f"[READY] {alias} in {load_s:.1f}s | VRAM={vram} | Free RAM={ram_free} GiB")

                    for pid in sel_prompts:
                        item = prompts_by_id[pid]
                        cell_dir = run_dir / pid / f"{m_key}_ctx{ctx}_bots{n_bots}_{args.mode}"
                        cell_dir.mkdir(parents=True, exist_ok=True)
                        print(f"  [RUN] {pid} ({args.mode}, {n_bots} bot(s)) ...")
                        if args.mode == "race":
                            res = run_race(args.port, alias, item, n_bots, cell_dir, args.max_tokens, args.reasoning_budget, args.temp)
                        else:
                            res = run_swarm(args.port, alias, item, n_bots, cell_dir, args.max_tokens, args.reasoning_budget, args.temp)

                        rec = {
                            "run_id": run_id,
                            "prompt_id": pid,
                            "model": m_key,
                            "ctx": ctx,
                            "bots": n_bots,
                            "load_s": round(load_s, 2),
                            "vram": vram,
                            "free_ram_gib": ram_free,
                            **res,
                        }
                        records.append(rec)
                        with open(jsonl_path, "a", encoding="utf-8") as jf:
                            jf.write(json.dumps(rec) + "\n")
                        base = item["reddit_baselines"][0]
                        speedup = base["wall_seconds"] / max(res["wall_s"], 0.1)
                        print(
                            f"  [DONE] {pid} | wall={res['wall_s']:.1f}s (vs Reddit {base['wall_human']} -> {speedup:.1f}x!) "
                            f"| agg={res['agg_tps']:.1f} t/s | score={res['best_score']}/100 ({res['best_checks']}) "
                            f"| lines={res['best_lines']} | saved -> {res['best_artifact']}"
                        )
                finally:
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except Exception:
                        proc.kill()
                    fh.close()
                    time.sleep(2.0)

    write_markdown_report(run_dir, records, prompts_by_id)
    print(f"\n=== ALL DONE! Report written to: {run_dir / 'REPORT.md'} ===")

if __name__ == "__main__":
    main()
