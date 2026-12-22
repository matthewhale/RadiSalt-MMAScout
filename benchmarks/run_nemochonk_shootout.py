"""Head-to-head shootout on NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano, 95B-A7B):
  1. Original  : Xylolabs NemoChonk-Nano-95B-A7B-Preview-IQ1_S.gguf (20.05 GiB, 0L)
  2. MMAScout  : NemoChonk-Nano-95B-A7B-Preview-IQ1_S-MXFP4-2L.gguf (24.08 GiB, blk.3,4,36,37 native MXFP4)

Runs on llama-server.exe CUDA (127.0.0.1:8095, zero firewall popups) with Mistral v15 template,
measuring 1-slot & 4-slot tok/s, VRAM/RAM, IFEval+JSON (4), GSM8K-50, and HumanEval-50.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_bookend_sweep as B

LLAMA_SERVER = r"E:\Tools\llama-b13468-cuda\llama-server.exe"
TEMPLATE = r"E:\Models\gguf\NemoChonk-Nano-95B-A7B-Preview\mistral_v15.jinja"
OUT_DIR = Path(r"C:\Projects\RadiSalt-MMAScout\benchmarks\results")
STUDIO_URL = os.environ.get("MMASCOUT_STUDIO_URL", "http://127.0.0.1:8089").rstrip("/")
PORT = 8095
B.PORT = PORT
B.URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
B.SKIP_AIME = True

VARIANTS = [
    {
        "tag": "NemoChonk_IQ1S_0L",
        "label": "Original · NemoChonk IQ1_S (0L MXFP4)",
        "bookends_per_end": 0,
        "mxfp4_layers": [],
        "gguf": r"E:\Models\gguf\NemoChonk-Nano-95B-A7B-Preview\NemoChonk-Nano-95B-A7B-Preview-IQ1_S.gguf",
    },
    {
        "tag": "NemoChonk_IQ1S_2L",
        "label": "MMAScout · NemoChonk IQ1_S + 2L MXFP4 (blk.3,4,36,37)",
        "bookends_per_end": 2,
        "mxfp4_layers": [3, 4, 36, 37],
        "gguf": r"E:\Models\gguf\NemoChonk-Nano-95B-A7B-Preview\NemoChonk-Nano-95B-A7B-Preview-IQ1_S-MXFP4-2L.gguf",
    },
]


def _studio_available() -> bool:
    try:
        r = urllib.request.urlopen(f"{STUDIO_URL}/api/mmascout/server/status", timeout=1.5)
        return r.status == 200
    except Exception:
        return False


def _studio_post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"{STUDIO_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def start_llama(gguf_path: str, alias: str):
    if _studio_available():
        t0 = time.perf_counter()
        _studio_post("/api/mmascout/server/start", {
            "model_path": gguf_path,
            "port": PORT,
            "ctx": 32768,
            "slots": 4,
            "open_browser": False,
        })
        while time.perf_counter() - t0 < 180:
            try:
                st = json.loads(urllib.request.urlopen(f"{STUDIO_URL}/api/mmascout/server/status", timeout=2).read())
                if st.get("status") == "running":
                    B.URL = f"{STUDIO_URL}/engine/v1/chat/completions"
                    return "STUDIO", None, round(time.perf_counter() - t0, 1)
                if st.get("status") == "error":
                    raise RuntimeError(f"MMAScout Studio server error: {st.get('error')}")
            except RuntimeError:
                raise
            except Exception:
                pass
            time.sleep(1.0)
        raise TimeoutError("MMAScout Studio server did not become ready in 180s")

    B.URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
    log_path = OUT_DIR / f"nemochonk_{alias}.log"
    log_f = open(log_path, "w", encoding="utf-8")
    cmd = [
        LLAMA_SERVER,
        "-m", gguf_path,
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "-ngl", "99",
        "-fa", "on",
        "-c", "32768",
        "-np", "4",
        "--fit", "on",
        "--moe-cache-fit",
        "--jinja",
        "--chat-template-file", TEMPLATE,
        "--alias", alias,
    ]
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 180:
        if proc.poll() is not None:
            log_f.close()
            raise RuntimeError(f"llama-server exited early ({proc.returncode}); see {log_path}")
        try:
            r = urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            if r.status == 200:
                return proc, log_f, round(time.perf_counter() - t0, 1)
        except Exception:
            pass
        time.sleep(1.0)
    proc.terminate()
    log_f.close()
    raise TimeoutError("llama-server did not become healthy in 180s")


def eval_variant(v: dict) -> dict:
    tag = v["tag"]
    out_file = OUT_DIR / f"{tag}.json"
    pack_gib = round(os.path.getsize(v["gguf"]) / (1024**3), 2)
    print(f"\n================ {v['label']} ({pack_gib} GiB) ================", flush=True)

    proc, log_f, load_s = start_llama(v["gguf"], tag)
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
        _, _, tok1, _, dt1 = B.call_llm(tag, tp_prompt, max_tokens=512, temp=0.0)
        tps_1slot = round(tok1 / max(dt1, 0.01), 1)

        t4 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as ex:
            res4 = list(ex.map(lambda _: B.call_llm(tag, tp_prompt, max_tokens=512, temp=0.0), range(4)))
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
            c, _, tok, fin, dt = B.call_llm(tag, pr, max_tokens=1024, temp=0.0)
            try:
                ok = bool(chk(c))
            except Exception:
                ok = False
            if_items.append({"id": cid, "ok": ok, "tok": tok})
        if_ok = sum(1 for x in if_items if x["ok"])
        print(f"  IFEval+JSON: {if_ok}/4", flush=True)

        # 3. GSM8K-50 (4-slot concurrent, temp=0)
        gsm_rows = [json.loads(l) for l in open(r"E:\Projects\InferenceWork\sweep\data\gsm8k-test.jsonl", encoding="utf-8") if l.strip()][:50]

        def eval_gsm(iv):
            idx, row = iv
            exp = row["answer"].split("####")[-1].strip().replace(",", "")
            p = f"Solve this grade-school math problem. Put your final numeric answer after #### at the end.\n\n{row['question']}"
            c, r, tok, fin, dt = B.call_llm(tag, p, max_tokens=4096, temp=0.0)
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

        # 4. HumanEval-50 (4-slot concurrent, temp=0)
        he_rows = [json.loads(l) for l in open(r"E:\Projects\InferenceWork\sweep\data\HumanEval.jsonl", encoding="utf-8") if l.strip()][:50]

        def eval_he(row):
            tid = row["task_id"]
            p = f"Complete the following Python function. Return ONLY the complete Python code inside a ```python``` block.\n\n```python\n{row['prompt']}\n```"
            c, r, tok, fin, dt = B.call_llm(tag, p, max_tokens=4096, temp=0.0)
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
            "tag": tag,
            "label": v["label"],
            "bookends_per_end": v["bookends_per_end"],
            "mxfp4_layers": v["mxfp4_layers"],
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
        out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    finally:
        if proc == "STUDIO":
            try:
                _studio_post("/api/mmascout/server/stop", {})
            except Exception:
                pass
        else:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
            if log_f:
                log_f.close()
        time.sleep(2)


def main():
    results = []
    for v in VARIANTS:
        results.append(eval_variant(v))
    (OUT_DIR / "nemochonk_shootout_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== NEMOCHONK SHOOTOUT COMPLETE ===", flush=True)
    for r in results:
        print(
            f"  {r['label']}: {r['pack_gib']} GiB | VRAM={r['vram_mib']} MiB | "
            f"1s={r['throughput']['one_slot_tps']} t/s | 4s={r['throughput']['four_slot_agg_tps']} t/s | "
            f"IFEval={r['ifeval']['passed']}/4 | GSM8K={r['gsm8k50']['passed']}/50 ({r['gsm8k50']['mean_tok']}t) | "
            f"HE={r['humaneval50']['passed']}/50 ({r['humaneval50']['mean_tok']}t)",
            flush=True,
        )


if __name__ == "__main__":
    main()
