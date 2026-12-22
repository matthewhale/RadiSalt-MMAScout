"""Benchmark native Mistral-5-Nano-Preview-MXFP4.basalt (55.15 GiB) on our rebuilt
RadiSalt CUDA engine (basalt.exe with mistral5), using the exact same IFEval+JSON,
GSM8K-50, HumanEval-50, and 1-slot/4-slot throughput harness as run_nemochonk_shootout.py.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_bookend_sweep as B

OUT_DIR = Path(r"C:\Projects\RadiSalt-MMAScout\benchmarks\results")
PORT = 8095
B.PORT = PORT
B.URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
B.SKIP_AIME = True

PACK = os.environ.get("NEMOCHONK_PACK", r"E:\Models\basalt\Mistral-5-Nano-Preview-MXFP4.basalt")
TAG = os.environ.get("NEMOCHONK_TAG", "NemoChonk_Basalt_MXFP4")
LABEL = os.environ.get("NEMOCHONK_LABEL", "RadiSalt CUDA · Mistral-5-Nano-Preview Native MXFP4 (55.15 GiB)")


def start_basalt_mistral5():
    cfg = {
        "version": 2,
        "server": {"host": "127.0.0.1", "port": PORT},
        "engine": {
            "gpu": 0,
            "vision": "off",
            "resident-experts": True,
            "ple-io": "direct",
            "vram-reserve-mib": 800,
            "ram-reserve-mib": 0,
        },
        "models": [
            {
                "model": PACK,
                "alias": TAG,
                "max-context": 65536,
                "max-running": 4,
                "kv": "int8",
            }
        ],
    }
    cfg_path = OUT_DIR / f"{TAG}_serve.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    log_path = OUT_DIR / f"{TAG}.log"
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [B.PY, "-m", "serve.server", "--engine-bin", B.ENGINE, "--config", str(cfg_path)],
        cwd=B.SERVE_CWD,
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 240:
        if proc.poll() is not None:
            log_f.close()
            raise RuntimeError(f"basalt serve exited early ({proc.returncode}); see {log_path}")
        try:
            r = urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2)
            d = json.loads(r.read())
            for m in d.get("data", []):
                st = m.get("status", {}).get("value")
                if m.get("id") == TAG:
                    if st == "loaded":
                        return proc, log_f, round(time.perf_counter() - t0, 1)
                    if st == "failed":
                        raise RuntimeError(f"Model failed to load: {m.get('status')}")
        except RuntimeError:
            raise
        except Exception:
            pass
        time.sleep(2.0)
    proc.terminate()
    log_f.close()
    raise TimeoutError("basalt mistral5 did not load within 240s")


def main():
    pack_gib = round(os.path.getsize(PACK) / (1024**3), 2)
    print(f"\n================ {LABEL} ({pack_gib} GiB) ================", flush=True)
    proc, log_f, load_s = start_basalt_mistral5()
    try:
        vram_mib = B.query_vram_mib()
        mem_info = B.query_ram_and_disk()
        print(
            f"  Loaded in {load_s}s | VRAM={vram_mib} MiB | "
            f"RAM={mem_info.get('ram_used_gib')}/{mem_info.get('ram_total_gib')} GiB",
            flush=True,
        )

        # 1. Throughput: 1-slot & 4-slot
        tp_prompt = "Explain the difference between a B-tree and an LSM-tree in 200 words."
        _, _, tok1, _, dt1 = B.call_llm(TAG, tp_prompt, max_tokens=512, temp=0.0)
        tps_1slot = round(tok1 / max(dt1, 0.01), 1)

        t4 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as ex:
            res4 = list(ex.map(lambda _: B.call_llm(TAG, tp_prompt, max_tokens=512, temp=0.0), range(4)))
        dt4 = time.perf_counter() - t4
        tok4 = sum(x[2] for x in res4)
        tps_4slot = round(tok4 / max(dt4, 0.01), 1)
        print(f"  Throughput: 1-slot={tps_1slot} tok/s | 4-slot agg={tps_4slot} tok/s", flush=True)

        # 2. Strict IFEval + JSON (4)
        ifeval_cases = [
            ("json_3keys", 'Return ONLY a valid JSON object with keys "city", "population", and "country" for Tokyo. No markdown, no extra text.',
             lambda s: isinstance(json.loads(s.strip()), dict) and {"city", "population", "country"}.issubset(json.loads(s.strip()).keys())),
            ("exact_5words", "Respond with EXACTLY 5 words describing the ocean. No punctuation.",
             lambda s: len(s.strip().split()) == 5 and all(ch.isalnum() or ch.isspace() for ch in s.strip())),
            ("no_letter_e", "Write a 2-sentence paragraph about a cat without using the letter 'e' or 'E' anywhere.",
             lambda s: len(s.strip()) >= 20 and "e" not in s.lower()),
            ("csv_3rows", "Output ONLY 3 lines of CSV with header `id,color,count` followed by 2 data rows. No markdown, no extra text.",
             lambda s: len([l for l in s.strip().splitlines() if l.strip()]) == 3 and s.strip().splitlines()[0].strip() == "id,color,count"),
        ]
        if_items = []
        for cid, pr, chk in ifeval_cases:
            c, _, tok, fin, dt = B.call_llm(TAG, pr, max_tokens=1024, temp=0.0)
            try:
                ok = bool(chk(c))
            except Exception:
                ok = False
            if_items.append({"id": cid, "ok": ok, "tok": tok})
        if_ok = sum(1 for x in if_items if x["ok"])
        print(f"  IFEval+JSON: {if_ok}/4", flush=True)

        # 3. GSM8K-50
        gsm_rows = [json.loads(l) for l in open(r"E:\Projects\InferenceWork\sweep\data\gsm8k-test.jsonl", encoding="utf-8") if l.strip()][:50]

        def eval_gsm(iv):
            idx, row = iv
            exp = row["answer"].split("####")[-1].strip().replace(",", "")
            p = f"Solve this grade-school math problem. Put your final numeric answer after #### at the end.\n\n{row['question']}"
            c, r, tok, fin, dt = B.call_llm(TAG, p, max_tokens=4096, temp=0.0)
            got = B.extract_gsm_num((c or "") + "\n" + (r or ""))
            try:
                ok = got is not None and abs(float(got) - float(exp)) < 1e-6
            except Exception:
                ok = (got == exp)
            return {"id": f"gsm-{idx:03d}", "ok": ok, "exp": exp, "got": got, "tok": tok, "finish": fin, "s": round(dt, 2)}

        t_g = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as ex:
            gsm_res = list(ex.map(eval_gsm, enumerate(gsm_rows)))
        gsm_wall = round(time.perf_counter() - t_g, 2)
        gsm_ok = sum(1 for x in gsm_res if x["ok"])
        gsm_mean_tok = round(sum(x["tok"] for x in gsm_res) / len(gsm_res), 1)
        print(f"  GSM8K-50: {gsm_ok}/50 ({round(100*gsm_ok/50, 1)}%) | mean_tok={gsm_mean_tok} | wall={gsm_wall}s", flush=True)

        # 4. HumanEval-50
        he_rows = [json.loads(l) for l in open(r"E:\Projects\InferenceWork\sweep\data\HumanEval.jsonl", encoding="utf-8") if l.strip()][:50]

        def eval_he(row):
            tid = row["task_id"]
            p = f"Complete the following Python function. Return ONLY the complete Python code inside a ```python``` block.\n\n```python\n{row['prompt']}\n```"
            c, r, tok, fin, dt = B.call_llm(TAG, p, max_tokens=4096, temp=0.0)
            code = B.extract_code(c or r, row["entry_point"])
            ok = B.run_humaneval_test(row["prompt"], code, row["test"], row["entry_point"])
            return {"id": tid, "ok": ok, "tok": tok, "finish": fin, "s": round(dt, 2)}

        t_h = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as ex:
            he_res = list(ex.map(eval_he, he_rows))
        he_wall = round(time.perf_counter() - t_h, 2)
        he_ok = sum(1 for x in he_res if x["ok"])
        he_mean_tok = round(sum(x["tok"] for x in he_res) / len(he_res), 1)
        print(f"  HumanEval-50: {he_ok}/50 ({round(100*he_ok/50, 1)}%) | mean_tok={he_mean_tok} | wall={he_wall}s", flush=True)

        result = {
            "tag": TAG,
            "label": LABEL,
            "pack_gib": pack_gib,
            "vram_mib": vram_mib,
            "memory": mem_info,
            "load_s": load_s,
            "throughput": {"one_slot_tps": tps_1slot, "four_slot_agg_tps": tps_4slot},
            "ifeval": {"passed": if_ok, "total": 4, "pct": round(100 * if_ok / 4, 1), "items": if_items},
            "gsm8k50": {
                "passed": gsm_ok, "total": 50, "pct": round(100 * gsm_ok / 50, 1),
                "mean_tok": gsm_mean_tok, "wall_s": gsm_wall,
                "fails": [x["id"] for x in gsm_res if not x["ok"]],
                "items": gsm_res,
            },
            "humaneval50": {
                "passed": he_ok, "total": 50, "pct": round(100 * he_ok / 50, 1),
                "mean_tok": he_mean_tok, "wall_s": he_wall,
                "fails": [x["id"] for x in he_res if not x["ok"]],
                "items": he_res,
            },
        }
        (OUT_DIR / f"{TAG}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("\n=== BASALT MISTRAL5 MXFP4 COMPLETE ===", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        log_f.close()


if __name__ == "__main__":
    main()
