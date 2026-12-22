"""Head-to-head shootout runner for DeepSeek-V4.1-Flash-1214 (552B-A16B) packs on RadiSalt CUDA (port 8095).

Supports incremental checkpointing & resume (skips already-completed items in <tag>.json) and 1800s HTTP timeout
for long reasoning chains on SSD-streamed 552B models.
"""
from __future__ import annotations

import argparse
import json
import re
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
PORT = 8095
OUT_DIR = Path(r"C:\Projects\RadiSalt-MMAScout\benchmarks\results")


def call_llm_long(model: str, prompt: str, max_tokens: int = 2048, temp: float = 0.0, timeout: int = 1800):
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    ch = (data.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    tok = int((data.get("usage") or {}).get("completion_tokens") or 0)
    fin = ch.get("finish_reason") or ""
    return content, reasoning, tok, fin, dt


def parse_tier_summary(log_text: str) -> dict:
    info: dict = {}
    for line in log_text.splitlines():
        if "loaded   " in line:
            info["loaded_line"] = line.strip()
        m = re.search(r"(\d+)\s+experts?\s+on\s+SSD\s+\(([\d.]+\s*GiB)\)", line, re.I)
        if m:
            info["disk_spill_experts"] = int(m.group(1))
            info["disk_spill_gib"] = m.group(2)
        m2 = re.search(r"tg=\d+\s+([\d.]+)t/s.*hit=([\d.]+)%.*ssd=([\d.]+)%", line)
        if m2:
            info["last_tg_tps"] = float(m2.group(1))
            info["last_hit_pct"] = float(m2.group(2))
            info["last_ssd_pct"] = float(m2.group(3))
    return info


def save_state(out_path: Path, state: dict) -> None:
    out_path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to .basalt pack")
    ap.add_argument("--tag", required=True, help="Output result tag (without .json)")
    ap.add_argument("--label", required=True, help="Human-readable label")
    ap.add_argument("--alias", default="deepseek-v41-flash")
    ap.add_argument("--max-running", type=int, default=1)
    ap.add_argument("--max-context", type=int, default=32768)
    ap.add_argument("--gsm-n", type=int, default=16)
    ap.add_argument("--he-n", type=int, default=16)
    ap.add_argument("--resume", action="store_true", help="Resume from existing <tag>.json")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / f"{args.tag}.log"
    out_path = OUT_DIR / f"{args.tag}.json"

    state: dict = {}
    if args.resume and out_path.exists():
        state = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"Resuming from {out_path}", flush=True)

    state.setdefault("tag", args.tag)
    state.setdefault("label", args.label)
    state.setdefault("engine", "RadiSalt CUDA")
    state.setdefault("model_path", args.model)
    state["size_gib"] = round(Path(args.model).stat().st_size / (1024 ** 3), 2)

    cmd = [
        BASALT_PY, "-m", "serve.server",
        "--engine-bin", ENGINE_BIN,
        "--model", args.model,
        "--host", "127.0.0.1", "--port", str(PORT), "--gpu", "0",
        "--max-context", str(args.max_context),
        "--max-running", str(args.max_running),
        "--kv", "fp8", "--fit-max-tokens",
        "--checkpoint-pool-mib", "1024",
        "--ram-reserve-mib", "2048",
        "--stall-seconds", "300",
        "--request-lines",
        "--spec", "0",
        "--vision", "off",
        "--ple-io", "direct",
        "--alias", args.alias,
    ]
    print(f"=== Launching {args.label} ===", flush=True)
    t0 = time.perf_counter()
    fh = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=BASALT, stdout=fh, stderr=subprocess.STDOUT)
    try:
        ready = False
        while time.perf_counter() - t0 < 420:
            if proc.poll() is not None:
                fh.close()
                tail = log_path.read_text(errors="replace")[-3000:]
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
            raise TimeoutError("DeepSeek did not become ready in 420s")

        state["load_s"] = round(time.perf_counter() - t0, 1)
        state["vram_mib"] = B.query_vram_mib()
        state["memory"] = B.query_ram_and_disk()
        fh.flush()
        state["tier_info"] = parse_tier_summary(log_path.read_text(errors="replace"))
        print(f"READY in {state['load_s']}s | VRAM={state['vram_mib']} MiB | tier={state['tier_info']}", flush=True)

        # 1-slot speed (skip if already recorded)
        if not state.get("one_slot_steady_tg_tps"):
            _, _, tok1, _, dt1 = call_llm_long(
                args.alias,
                "Explain the difference between a B-tree and an LSM-tree in 120 words.",
                max_tokens=200,
                temp=0.0,
            )
            fh.flush()
            ti = parse_tier_summary(log_path.read_text(errors="replace"))
            state["one_slot_wall_tps"] = round(tok1 / max(dt1, 0.01), 2)
            state["one_slot_steady_tg_tps"] = ti.get("last_tg_tps")
            state["one_slot_tok"] = tok1
            state["tier_info"].update(ti)
            save_state(out_path, state)
            print(f"1-slot: {tok1} tok in {dt1:.1f}s = {state['one_slot_wall_tps']} tok/s (steady tg={state['one_slot_steady_tg_tps']} t/s)", flush=True)

        # IFEval + JSON
        ife_cases = [
            ("json_3keys", 'Return ONLY a valid JSON object with keys "city", "population", and "country" for Tokyo. No markdown, no extra text.',
             lambda s: isinstance(json.loads(s.strip()), dict) and {"city", "population", "country"}.issubset(json.loads(s.strip()).keys())),
            ("exact_5words", "Respond with EXACTLY 5 words describing the ocean. No punctuation.",
             lambda s: len(s.strip().split()) == 5 and all(ch.isalnum() or ch.isspace() for ch in s.strip())),
            ("no_letter_e", "Write a 2-sentence paragraph about a cat without using the letter 'e' or 'E' anywhere.",
             lambda s: len(s.strip()) >= 20 and "e" not in s.lower()),
            ("csv_3rows", "Output ONLY 3 lines of CSV with header `id,color,count` followed by 2 data rows. No markdown, no extra text.",
             lambda s: len([l for l in s.strip().splitlines() if l.strip()]) == 3 and s.strip().splitlines()[0].strip() == "id,color,count"),
        ]
        if_items = list((state.get("ifeval") or {}).get("items") or [])
        done_if = {x["id"] for x in if_items}
        for cid, pr, chk in ife_cases:
            if cid in done_if:
                continue
            try:
                c, _, tok, _, dt = call_llm_long(args.alias, pr, max_tokens=1024, temp=0.0)
                ok = bool(chk(c))
            except Exception as ex:
                ok, tok, dt = False, 0, 0.0
                print(f"    [IFEval] {cid} ERROR: {ex}", flush=True)
            if_items.append({"id": cid, "ok": ok, "tok": tok, "s": round(dt, 2)})
            passed = sum(1 for x in if_items if x["ok"])
            state["ifeval"] = {"passed": passed, "total": len(if_items), "pct": round(100 * passed / len(if_items), 1), "items": if_items}
            save_state(out_path, state)
            print(f"    [IFEval] {cid:<14s} ok={ok} tok={tok} s={dt:.1f}", flush=True)
        print(f"IFEval+JSON: {state['ifeval']['passed']}/{state['ifeval']['total']} ({state['ifeval']['pct']}%)", flush=True)

        # GSM8K
        gsm_rows = [json.loads(l) for l in open(r"E:\Projects\InferenceWork\sweep\data\gsm8k-test.jsonl", encoding="utf-8") if l.strip()][:args.gsm_n]
        gsm_items = list((state.get("gsm8k") or {}).get("items") or [])
        done_gsm = {x["id"] for x in gsm_items}
        for idx, row in enumerate(gsm_rows):
            gid = f"gsm-{idx:03d}"
            if gid in done_gsm:
                continue
            exp = row["answer"].split("####")[-1].strip().replace(",", "")
            p = f"Solve this grade-school math problem. Put your final numeric answer after #### at the end.\n\n{row['question']}"
            try:
                c, r, tok, fin, dt = call_llm_long(args.alias, p, max_tokens=2048, temp=0.0, timeout=1800)
                got = B.extract_gsm_num((c or "") + "\n" + (r or ""))
                try:
                    ok = got is not None and abs(float(got) - float(exp)) < 1e-6
                except Exception:
                    ok = (got == exp)
            except Exception as ex:
                ok, got, tok, fin, dt = False, None, 0, f"err:{ex}", 0.0
            gsm_items.append({"id": gid, "ok": ok, "exp": exp, "got": got, "tok": tok, "finish": fin, "s": round(dt, 2)})
            passed = sum(1 for x in gsm_items if x["ok"])
            mean_tok = round(sum(x["tok"] for x in gsm_items) / len(gsm_items), 1)
            state["gsm8k"] = {
                "passed": passed, "total": len(gsm_items), "pct": round(100 * passed / len(gsm_items), 1),
                "mean_tok": mean_tok, "fails": [x["id"] for x in gsm_items if not x["ok"]], "items": gsm_items,
            }
            save_state(out_path, state)
            print(f"    [GSM8K {idx+1:2d}/{args.gsm_n}] ok={ok} exp={exp} got={got} tok={tok} s={dt:.1f}", flush=True)
        print(f"GSM8K-{args.gsm_n}: {state['gsm8k']['passed']}/{state['gsm8k']['total']} ({state['gsm8k']['pct']}%) | mean_tok={state['gsm8k']['mean_tok']}", flush=True)

        # HumanEval
        he_rows = [json.loads(l) for l in open(r"E:\Projects\InferenceWork\sweep\data\HumanEval.jsonl", encoding="utf-8") if l.strip()][:args.he_n]
        he_items = list((state.get("humaneval") or {}).get("items") or [])
        done_he = {x["id"] for x in he_items}
        for idx, row in enumerate(he_rows):
            tid = row["task_id"]
            if tid in done_he:
                continue
            p = f"Complete the following Python function. Return ONLY the complete Python code inside a ```python``` block.\n\n```python\n{row['prompt']}\n```"
            try:
                c, r, tok, fin, dt = call_llm_long(args.alias, p, max_tokens=2048, temp=0.0, timeout=1800)
                code = B.extract_code(c or r, row["entry_point"])
                ok = B.run_humaneval_test(row["prompt"], code, row["test"], row["entry_point"])
            except Exception as ex:
                ok, tok, fin, dt = False, 0, f"err:{ex}", 0.0
            he_items.append({"id": tid, "ok": ok, "tok": tok, "finish": fin, "s": round(dt, 2)})
            passed = sum(1 for x in he_items if x["ok"])
            mean_tok = round(sum(x["tok"] for x in he_items) / len(he_items), 1)
            state["humaneval"] = {
                "passed": passed, "total": len(he_items), "pct": round(100 * passed / len(he_items), 1),
                "mean_tok": mean_tok, "fails": [x["id"] for x in he_items if not x["ok"]], "items": he_items,
            }
            save_state(out_path, state)
            print(f"    [HE    {idx+1:2d}/{args.he_n}] {tid:<14s} ok={ok} tok={tok} s={dt:.1f}", flush=True)
        print(f"HumanEval-{args.he_n}: {state['humaneval']['passed']}/{state['humaneval']['total']} ({state['humaneval']['pct']}%) | mean_tok={state['humaneval']['mean_tok']}", flush=True)

        fh.flush()
        state["tier_info"].update(parse_tier_summary(log_path.read_text(errors="replace")))
        save_state(out_path, state)
        print(f"COMPLETE & SAVED: {out_path}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        fh.close()


if __name__ == "__main__":
    main()
