"""Card-Aligned Speed + Accuracy Shootout for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)
on RadiSalt CUDA (basalt.exe mistral5 + MMQ INT8 Tensor Core prefill + VRAM reserve 350 MiB).

Runs official Mistral 5 sampling (temp=1.0, top_p=1.0, min_p=0.005, reasoning_effort="max"):
  - 1-slot steady decode + 4-slot aggregate decode + MTP acc%/dl/hit%
  - 4K & 16K Needle-in-a-Haystack MMQ prefill tok/s + exact pass/fail
  - IFEval-4 (strict format)
  - GSM8K-50 (4-way parallel)
  - HumanEval-50 (4-way parallel)
  - AIME 2025-I (15 hard olympiad problems, reasoning_effort="max", 4-way parallel)
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_bookend_sweep as B  # noqa: E402

RESULTS_DIR = Path(r"C:\Projects\RadiSalt-MMAScout\benchmarks\results")
SWEEP_DATA = Path(r"E:\Projects\InferenceWork\sweep\data")


def call_mistral5(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int = 4096,
    temp: float = 1.0,
    top_p: float = 1.0,
    min_p: float = 0.005,
    reasoning_effort: str = "max",
    timeout: int = 600,
) -> tuple[str, str, int, int, float]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": top_p,
        "min_p": min_p,
        "reasoning_effort": reasoning_effort,
        "stream": False,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = d["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    usage = d.get("usage") or {}
    ctok = int(usage.get("completion_tokens") or 0)
    ptok = int(usage.get("prompt_tokens") or 0)
    return content, reasoning, ctok, ptok, dt


def extract_aime_int(text: str) -> str | None:
    if not text:
        return None
    # Prefer \boxed{...}
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        nums = re.findall(r"-?\d+", boxed[-1].replace(",", ""))
        if nums:
            return str(int(nums[-1]))
    # Fallback: "Answer: N" or final integer
    m = re.findall(r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*\$?(-?\d+)\$?", text, re.I)
    if m:
        return str(int(m[-1]))
    nums = re.findall(r"\b(\d{1,4})\b", text)
    if nums:
        return str(int(nums[-1]))
    return None


def parse_engine_log(log_path: Path) -> dict:
    txt = log_path.read_text(errors="replace")
    out: dict = {"placed": {}, "pp_4k_tps": None, "pp_16k_tps": None, "peak_tg_1slot": 0.0, "acc_list": [], "dl_list": [], "hit_list": []}
    for line in txt.splitlines():
        m = re.search(r"loaded\s+([\d.]+)GiB\s+([\d.]+)s\s+(.*)", line)
        if m:
            out["loaded_gib"] = float(m.group(1))
            out["load_s"] = float(m.group(2))
            out["placement"] = m.group(3).strip()
        m2 = re.search(r"pp=(\d+)/\d+c\s+[\d.]+s\s+(\d+)t/s", line)
        if m2:
            pp_n, pp_tps = int(m2.group(1)), int(m2.group(2))
            if 3000 <= pp_n <= 5000:
                out["pp_4k_tps"] = pp_tps
            elif pp_n >= 14000:
                out["pp_16k_tps"] = pp_tps
        m3 = re.search(r"tg=(\d+)\s+([\d.]+)t/s\s+acc=(\d+)%\s+dl=([\d.]+).*?hit=([\d.]+)%", line)
        if m3:
            tg_n, tps, acc, dl, hit = int(m3.group(1)), float(m3.group(2)), int(m3.group(3)), float(m3.group(4)), float(m3.group(5))
            if tg_n >= 200 and tps > out["peak_tg_1slot"]:
                out["peak_tg_1slot"] = tps
            out["acc_list"].append(acc)
            out["dl_list"].append(dl)
            out["hit_list"].append(hit)
    if out["acc_list"]:
        out["mean_acc_pct"] = round(sum(out["acc_list"]) / len(out["acc_list"]), 1)
        out["mean_dl"] = round(sum(out["dl_list"]) / len(out["dl_list"]), 2)
        out["mean_hit_pct"] = round(sum(out["hit_list"]) / len(out["hit_list"]), 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--port", type=int, default=8096)
    ap.add_argument("--vram-reserve", type=int, default=350)
    ap.add_argument("--effort", default="max", choices=["low", "high", "max"])
    ap.add_argument("--aime-n", type=int, default=15)
    ap.add_argument("--gsm-n", type=int, default=50)
    ap.add_argument("--he-n", type=int, default=50)
    args = ap.parse_args()

    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    B.PORT = args.port
    B.URL = url
    cfg_path = RESULTS_DIR / f"{args.tag}_serve.json"
    log_path = RESULTS_DIR / f"{args.tag}.log"
    out_path = RESULTS_DIR / f"{args.tag}.json"

    cfg = {
        "version": 2,
        "server": {"host": "127.0.0.1", "port": args.port},
        "engine": {"gpu": 0, "vision": "off", "vram-reserve-mib": args.vram_reserve, "ram-reserve-mib": 0},
        "models": [{"model": args.pack, "alias": args.tag, "max-context": 32768, "max-running": 4, "kv": "int8"}],
    }
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    res: dict = {
        "tag": args.tag,
        "pack": args.pack,
        "pack_gib": round(Path(args.pack).stat().st_size / (1024**3), 2),
        "effort": args.effort,
        "vram_reserve_mib": args.vram_reserve,
        "sampling": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005},
    }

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
        res["load_wall_s"] = round(time.perf_counter() - t0, 1)
        res["vram_mib"] = B.query_vram_mib()
        print(f"[{args.tag}] Loaded in {res['load_wall_s']}s | VRAM={res['vram_mib']} MiB | Pack={res['pack_gib']} GiB", flush=True)

        # 1. Throughput: 1-slot & 4-slot
        _, _, tok1, _, dt1 = call_mistral5(url, args.tag, "Explain B-trees vs LSM-trees in 250 words.", max_tokens=512, reasoning_effort="low")
        res["tok_s_1slot"] = round(tok1 / dt1, 1)
        print(f"  1-slot: {res['tok_s_1slot']} tok/s ({tok1} tok in {dt1:.2f}s)", flush=True)

        t4 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as ex:
            r4 = list(ex.map(lambda _: call_mistral5(url, args.tag, "Explain Raft consensus in 250 words.", max_tokens=512, reasoning_effort="low"), range(4)))
        dt4 = time.perf_counter() - t4
        tok4 = sum(x[2] for x in r4)
        res["tok_s_4slot"] = round(tok4 / dt4, 1)
        print(f"  4-slot: {res['tok_s_4slot']} tok/s ({tok4} tok in {dt4:.2f}s)", flush=True)

        # 2. MMQ Long-Context Prefill + Needle (4K & 16K)
        needle = "The secret passkey for Project RadiSalt is 8492017."
        p4k = ("The quick brown fox jumps over the lazy dog in distributed consensus systems. " * 130) + f"\n{needle}\n" + ("The quick brown fox jumps over the lazy dog in distributed consensus systems. " * 130) + "\nWhat is the secret passkey for Project RadiSalt? Reply with only the number."
        a4, _, _, pt4, dt_4k = call_mistral5(url, args.tag, p4k, max_tokens=64, temp=0.0, reasoning_effort="low")
        p16k = ("Distributed storage engines balance write amplification and read latency across tiered NVMe arrays. " * 550) + f"\n{needle}\n" + ("Distributed storage engines balance write amplification and read latency across tiered NVMe arrays. " * 550) + "\nWhat is the secret passkey for Project RadiSalt? Reply with only the number."
        a16, _, _, pt16, dt_16k = call_mistral5(url, args.tag, p16k, max_tokens=64, temp=0.0, reasoning_effort="low")
        res["needle_4k"] = {"pass": "8492017" in a4, "prompt_tok": pt4, "wall_s": round(dt_4k, 2), "ans": a4.strip()[:40]}
        res["needle_16k"] = {"pass": "8492017" in a16, "prompt_tok": pt16, "wall_s": round(dt_16k, 2), "ans": a16.strip()[:40]}
        print(f"  Needle 4K: {'PASS' if res['needle_4k']['pass'] else 'FAIL'} ({pt4} tok in {dt_4k:.2f}s) | 16K: {'PASS' if res['needle_16k']['pass'] else 'FAIL'} ({pt16} tok in {dt_16k:.2f}s)", flush=True)

        # 3. IFEval-4
        ifeval_cases = [
            ("json_schema", 'Return ONLY a valid JSON object (no markdown fences) with exact keys "name" (string), "layers" (array of 3 integers), and "active" (boolean true).',
             lambda s: (lambda d: set(d.keys()) == {"name", "layers", "active"} and isinstance(d["name"], str) and isinstance(d["layers"], list) and len(d["layers"]) == 3 and all(isinstance(x, int) for x in d["layers"]) and d["active"] is True)(json.loads(s.strip()))),
            ("exact_words", "Write a single sentence of EXACTLY 7 words about oceans. Output only the sentence.",
             lambda s: len(s.strip().split()) == 7),
            ("no_letter_e", "Write a 2-sentence paragraph about a cat without using the letter 'e' or 'E' anywhere.",
             lambda s: len(s.strip()) >= 20 and "e" not in s.lower()),
            ("csv_3rows", "Output ONLY 3 lines of CSV with header `id,color,count` followed by 2 data rows. No markdown, no extra text.",
             lambda s: len([l for l in s.strip().splitlines() if l.strip()]) == 3 and s.strip().splitlines()[0].strip() == "id,color,count"),
        ]
        if_items = []
        for cid, pr, chk in ifeval_cases:
            c, _, tok, _, _ = call_mistral5(url, args.tag, pr, max_tokens=512, temp=0.0, reasoning_effort="low")
            try:
                ok = bool(chk(c))
            except Exception:
                ok = False
            if_items.append({"id": cid, "ok": ok, "tok": tok})
        if_ok = sum(1 for x in if_items if x["ok"])
        res["ifeval"] = {"passed": if_ok, "total": 4, "pct": round(100 * if_ok / 4, 1), "items": if_items}
        print(f"  IFEval: {if_ok}/4", flush=True)

        # 4. GSM8K-50 (using official sampling + effort)
        gsm_items = [json.loads(l) for l in (SWEEP_DATA / "gsm8k-test.jsonl").read_text(encoding="utf-8").splitlines()[: args.gsm_n]]
        t_g = time.perf_counter()
        def _gsm(item):
            gold = B.extract_gsm_num(item["answer"])
            prompt = f"Solve step by step and end with `#### <number>`.\n\n{item['question']}"
            c, r, tok, _, _ = call_mistral5(url, args.tag, prompt, max_tokens=2048, reasoning_effort=args.effort)
            pred = B.extract_gsm_num(c or r)
            return (pred == gold), tok
        with ThreadPoolExecutor(max_workers=4) as ex:
            g_res = list(ex.map(_gsm, gsm_items))
        g_pass = sum(1 for ok, _ in g_res if ok)
        g_tok = sum(t for _, t in g_res)
        res["gsm8k"] = {"passed": g_pass, "total": len(gsm_items), "pct": round(100 * g_pass / len(gsm_items), 1), "mean_tok": round(g_tok / len(gsm_items), 1), "wall_s": round(time.perf_counter() - t_g, 1)}
        print(f"  GSM8K-{len(gsm_items)}: {g_pass}/{len(gsm_items)} ({res['gsm8k']['pct']}%) | mean_tok={res['gsm8k']['mean_tok']} | {res['gsm8k']['wall_s']}s", flush=True)

        # 5. HumanEval-50
        he_items = [json.loads(l) for l in (SWEEP_DATA / "HumanEval.jsonl").read_text(encoding="utf-8").splitlines()[: args.he_n]]
        t_h = time.perf_counter()
        def _he(item):
            prompt = f"Complete the following Python function. Return ONLY the complete Python code inside a ```python``` block.\n\n{item['prompt']}"
            c, r, tok, _, _ = call_mistral5(url, args.tag, prompt, max_tokens=4096, reasoning_effort=args.effort)
            code = B.extract_code(c or r, item["entry_point"])
            ok = B.run_humaneval_test(item["prompt"], code, item["test"], item["entry_point"])
            return ok, tok
        with ThreadPoolExecutor(max_workers=4) as ex:
            h_res = list(ex.map(_he, he_items))
        h_pass = sum(1 for ok, _ in h_res if ok)
        h_tok = sum(t for _, t in h_res)
        res["humaneval"] = {"passed": h_pass, "total": len(he_items), "pct": round(100 * h_pass / len(he_items), 1), "mean_tok": round(h_tok / len(he_items), 1), "wall_s": round(time.perf_counter() - t_h, 1)}
        print(f"  HumanEval-{len(he_items)}: {h_pass}/{len(he_items)} ({res['humaneval']['pct']}%) | mean_tok={res['humaneval']['mean_tok']} | {res['humaneval']['wall_s']}s", flush=True)

        # 6. AIME 2025-I (hard non-saturated math, reasoning_effort=args.effort)
        aime_items = [json.loads(l) for l in (SWEEP_DATA / "aime2025-1.jsonl").read_text(encoding="utf-8").splitlines()[: args.aime_n]]
        t_a = time.perf_counter()
        def _aime(idx_item):
            idx, item = idx_item
            gold = str(int(item["answer"].strip()))
            prompt = f"Solve the following AIME math competition problem. Think carefully and put your final integer answer inside \\boxed{{}}.\n\n{item['question']}"
            c, r, tok, _, dt = call_mistral5(url, args.tag, prompt, max_tokens=16384, reasoning_effort=args.effort, timeout=900)
            pred = extract_aime_int(c) or extract_aime_int(r)
            ok = (pred == gold)
            print(f"    AIME[{idx+1:2d}/{len(aime_items)}] {'PASS' if ok else 'FAIL'} pred={pred} gold={gold} tok={tok} ({dt:.1f}s)", flush=True)
            return {"idx": idx + 1, "ok": ok, "pred": pred, "gold": gold, "tok": tok, "dt": round(dt, 1)}
        with ThreadPoolExecutor(max_workers=4) as ex:
            a_res = list(ex.map(_aime, enumerate(aime_items)))
        a_pass = sum(1 for x in a_res if x["ok"])
        a_tok = sum(x["tok"] for x in a_res)
        res["aime2025_1"] = {
            "passed": a_pass,
            "total": len(aime_items),
            "pct": round(100 * a_pass / len(aime_items), 1),
            "mean_tok": round(a_tok / len(aime_items), 1),
            "wall_s": round(time.perf_counter() - t_a, 1),
            "items": a_res,
        }
        print(f"  AIME 2025-I ({args.effort}): {a_pass}/{len(aime_items)} ({res['aime2025_1']['pct']}%) | mean_tok={res['aime2025_1']['mean_tok']} | {res['aime2025_1']['wall_s']}s", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        log_f.close()

    res["engine_stats"] = parse_engine_log(log_path)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}", flush=True)
    print(json.dumps({k: v for k, v in res.items() if k != "aime2025_1"}, indent=2))
    print("AIME 2025-I:", {k: v for k, v in res.get("aime2025_1", {}).items() if k != "items"})


if __name__ == "__main__":
    main()
