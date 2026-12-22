"""Head-to-head A/B/C/D bookend sweep on Qwen4-35B-A3B UD-IQ1_S:
  A: 0 bookends (plain UD-IQ1_S)
  B: 2 bookends/end (layers 0,1,38,39 = 4 MXFP8 layers)
  C: 3 bookends/end (layers 0,1,2,37,38,39 = 6 MXFP8 layers)
  D: 4 bookends/end (layers 0,1,2,3,36,37,38,39 = 8 MXFP8 layers)
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PY = r"E:\Tools\basalt\basalt-v0.7.0-windows-x64\.venv\Scripts\python.exe"
ENGINE = r"E:\Projects\InferenceWork\basalt-latest\bin\basalt.exe"
SERVE_CWD = r"C:\Projects\RadiSalt-MMAScout\engines\cuda"
OUT_DIR = Path(r"C:\Projects\RadiSalt-MMAScout\benchmarks\results")
PORT = 8089
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
SKIP_AIME = False

VARIANTS = [
    {
        "tag": "A_0L",
        "label": "A · Plain UD-IQ1_S (0 MXFP8)",
        "bookends_per_end": 0,
        "mxfp8_layers": [],
        "pack": r"E:\Models\basalt\Qwen4-35B-A3B-UD-IQ1_S.basalt",
    },
    {
        "tag": "A1_1L",
        "label": "1L · UD-IQ1_S + 1L MXFP8 (0,39)",
        "bookends_per_end": 1,
        "mxfp8_layers": [0, 39],
        "pack": r"E:\Models\basalt\Qwen4-35B-A3B-UD-IQ1_S-MX8-1L.basalt",
    },
    {
        "tag": "B_2L",
        "label": "B · UD-IQ1_S + 2L MXFP8 (0,1,38,39)",
        "bookends_per_end": 2,
        "mxfp8_layers": [0, 1, 38, 39],
        "pack": r"E:\Models\basalt\Qwen4-35B-A3B-UD-IQ1_S-MX8-Bookends.basalt",
    },
    {
        "tag": "C_3L",
        "label": "C · UD-IQ1_S + 3L MXFP8 (0-2,37-39)",
        "bookends_per_end": 3,
        "mxfp8_layers": [0, 1, 2, 37, 38, 39],
        "pack": r"E:\Models\basalt\Qwen4-35B-A3B-UD-IQ1_S-MX8-3L.basalt",
    },
    {
        "tag": "D_4L",
        "label": "D · UD-IQ1_S + 4L MXFP8 (0-3,36-39)",
        "bookends_per_end": 4,
        "mxfp8_layers": [0, 1, 2, 3, 36, 37, 38, 39],
        "pack": r"E:\Models\basalt\Qwen4-35B-A3B-UD-IQ1_S-MX8-4L.basalt",
    },
    {
        "tag": "Base_IQ3",
        "label": "Base · Unmodified UD-IQ3_XXS (0 MXFP8)",
        "bookends_per_end": 0,
        "mxfp8_layers": [],
        "pack": r"E:\Models\basalt\Qwen4-35B-A3B-UD-IQ3_XXS.basalt",
    },
    {
        "tag": "Base_NVFP4",
        "label": "Base · Unmodified NVFP4 Basalt (0 MXFP8)",
        "bookends_per_end": 0,
        "mxfp8_layers": [],
        "pack": r"E:\Models\basalt\Qwen4-35B-A3B-NVFP4-MMAScout.basalt",
    },
    {
        "tag": "Ref_NVFP4_MX8",
        "label": "Ref · NVFP4 + 2L MXFP8 (0,1,38,39)",
        "bookends_per_end": 2,
        "mxfp8_layers": [0, 1, 38, 39],
        "pack": r"E:\Models\basalt\Qwen4-35B-A3B-NVFP4-MX8-MMAScout.basalt",
    },
]


def post_json(url, payload, timeout=60):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def unload_8081():
    for attempt in range(20):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8081/health", timeout=5) as r:
                h = json.loads(r.read().decode("utf-8"))
            if not h.get("loaded") and not h.get("loading"):
                print("8081 is unloaded.", flush=True)
                return
            if h.get("loading"):
                time.sleep(2)
                continue
            r = post_json("http://127.0.0.1:8081/v1/unload", {"model": "qwen4-35b-a3b-nvfp4-mx8-mmascout"}, timeout=30)
            print("Unloaded 8081:", r.get("status"), flush=True)
            time.sleep(3)
            return
        except Exception as e:
            print(f"8081 unload retry {attempt+1}: {e}", flush=True)
            time.sleep(3)


def reload_8081():
    try:
        r = post_json("http://127.0.0.1:8081/v1/load", {"model": "qwen4-35b-a3b-nvfp4-mx8-mmascout"}, timeout=30)
        print("Triggered reload on 8081:", r, flush=True)
    except Exception as e:
        print("8081 reload note:", e, flush=True)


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


def query_ram_and_disk(port=None):
    """Return dict with ram_used_gib, ram_total_gib, basalt_ram_gib, disk_spill_gib, disk_read_mbs."""
    info = {
        "ram_used_gib": None,
        "ram_total_gib": None,
        "basalt_ram_gib": None,
        "disk_spill_gib": 0.0,
        "disk_read_mbs": 0.0,
    }
    try:
        import ctypes
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        m = MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        info["ram_total_gib"] = round(m.ullTotalPhys / (1024 ** 3), 2)
        info["ram_used_gib"] = round((m.ullTotalPhys - m.ullAvailPhys) / (1024 ** 3), 2)
    except Exception:
        pass
    try:
        p = port or PORT
        with urllib.request.urlopen(f"http://127.0.0.1:{p}/status", timeout=3) as r:
            st = json.loads(r.read().decode("utf-8"))
        eng = st.get("engine") or {}
        hw = st.get("hardware") or {}
        if eng.get("ram_experts_mib") is not None:
            info["basalt_ram_gib"] = round(eng["ram_experts_mib"] / 1024.0, 2)
        spill = eng.get("spill") or {}
        if spill.get("bytes"):
            info["disk_spill_gib"] = round(spill["bytes"] / (1024 ** 3), 2)
        if hw.get("disk_read_mb") is not None:
            info["disk_read_mbs"] = round(float(hw["disk_read_mb"]), 1)
    except Exception:
        pass
    return info


def start_server(pack_path, alias):
    cmd = [
        PY, "-m", "serve.server",
        "--engine-bin", ENGINE,
        "--model", pack_path,
        "--alias", alias,
        "--port", str(PORT),
        "--max-context", "65536",
        "--kv", "nvfp4",
        "--max-running", "4",
    ]
    log_path = OUT_DIR / f"sweep_{alias}.log"
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=SERVE_CWD, stdout=log_f, stderr=subprocess.STDOUT)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 240:
        if proc.poll() is not None:
            log_f.close()
            raise RuntimeError(f"Server exited early ({proc.returncode}); see {log_path}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    data = json.loads(r.read().decode("utf-8"))
                    if data.get("loaded") is True:
                        return proc, log_f, round(time.perf_counter() - t0, 1)
        except Exception:
            pass
        time.sleep(1.5)
    proc.terminate()
    log_f.close()
    raise TimeoutError(f"Server failed to become ready in 240s; see {log_path}")


def stop_server(proc, log_f):
    try:
        proc.terminate()
        proc.wait(timeout=15)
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


def call_llm(model, prompt, max_tokens=4096, temp=0.0):
    t0 = time.perf_counter()
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 1.0 if temp == 0.0 else 0.95,
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    u = data.get("usage", {})
    return content, reasoning, u.get("completion_tokens", 0), data["choices"][0].get("finish_reason"), dt


def extract_gsm_num(text):
    m = re.findall(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m[-1].replace(",", "")
    m = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if m:
        nums = re.findall(r"-?[\d,]+(?:\.\d+)?", m[-1])
        if nums:
            return nums[-1].replace(",", "")
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text[-300:])
    return nums[-1].replace(",", "") if nums else None


def extract_aime_int(text):
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        nums = re.findall(r"-?\d+", boxed[-1])
        if nums:
            return nums[-1]
    nums = re.findall(r"\b\d{1,4}\b", text[-500:])
    return nums[-1] if nums else None


def extract_code(text, entry_point):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    if blocks:
        for b in reversed(blocks):
            if f"def {entry_point}" in b:
                return b
        return blocks[-1]
    return text


def run_humaneval_test(prompt_code, completion_code, test_code, entry_point):
    code = completion_code
    if f"def {entry_point}" not in code:
        code = prompt_code + "\n" + code
    full = f"{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(full)
        fname = f.name
    try:
        r = subprocess.run([sys.executable, fname], capture_output=True, text=True, timeout=10)
        return r.returncode == 0
    except Exception:
        return False
    finally:
        try:
            os.unlink(fname)
        except OSError:
            pass


def eval_variant(v):
    tag = v["tag"]
    out_file = OUT_DIR / f"iq1s_bookend_{tag}.json"
    if out_file.exists():
        print(f"=== {v['label']} already exists, loading cached result ===", flush=True)
        return json.loads(out_file.read_text(encoding="utf-8"))

    pack_gib = round(os.path.getsize(v["pack"]) / (1 << 30), 3)
    print(f"\n=== Starting {v['label']} ({pack_gib} GiB) ===", flush=True)
    proc, log_f, load_s = start_server(v["pack"], tag)
    try:
        vram_mib = query_vram_mib()
        mem_info = query_ram_and_disk(PORT)
        print(
            f"  Ready in {load_s}s | VRAM={vram_mib} MiB | "
            f"RAM={mem_info['ram_used_gib']}/{mem_info['ram_total_gib']} GiB "
            f"(experts={mem_info['basalt_ram_gib']} GiB) | "
            f"Disk={pack_gib} GiB (spill={mem_info['disk_spill_gib']} GiB)",
            flush=True,
        )

        # 1. Throughput (1-slot & 4-slot, 256 tok)
        tp_prompt = "Write a detailed technical essay explaining how GPU memory hierarchies (L1, L2, HBM, PCIe, host DRAM, NVMe) interact during sparse MoE inference."
        _, _, t1_tok, _, t1_dt = call_llm(tag, tp_prompt, max_tokens=256, temp=0.0)
        tps_1slot = round(t1_tok / t1_dt, 1) if t1_dt > 0 else 0.0

        t4_0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as ex:
            t4_res = list(ex.map(lambda i: call_llm(tag, f"{tp_prompt} Focus area #{i+1}.", max_tokens=256, temp=0.0), range(4)))
        t4_wall = time.perf_counter() - t4_0
        tps_4slot = round(sum(r[2] for r in t4_res) / t4_wall, 1) if t4_wall > 0 else 0.0
        print(f"  Throughput: 1-slot={tps_1slot} tok/s | 4-slot agg={tps_4slot} tok/s", flush=True)

        # 2. Strict IFEval + JSON (4 prompts)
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
            c, _, tok, fin, dt = call_llm(tag, pr, max_tokens=512, temp=0.0)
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
            c, r, tok, fin, dt = call_llm(tag, p, max_tokens=4096, temp=0.0)
            got = extract_gsm_num((c or "") + "\n" + (r or ""))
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
            c, r, tok, fin, dt = call_llm(tag, p, max_tokens=4096, temp=0.0)
            code = extract_code(c or r, row["entry_point"])
            ok = run_humaneval_test(row["prompt"], code, row["test"], row["entry_point"])
            return {"id": tid, "ok": ok, "tok": tok, "finish": fin, "s": round(dt, 2)}

        t_h = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as ex:
            he_res = list(ex.map(eval_he, he_rows))
        he_wall = round(time.perf_counter() - t_h, 2)
        he_ok = sum(1 for x in he_res if x["ok"])
        he_mean_tok = round(sum(x["tok"] for x in he_res) / len(he_res), 1)
        print(f"  HumanEval-50: {he_ok}/50 ({round(100*he_ok/50, 1)}%) | mean_tok={he_mean_tok} | wall={he_wall}s", flush=True)

        # 5. AIME 2026 first 10 problems (temp=0, max_tokens=32768, 2-slot concurrent)
        if SKIP_AIME:
            aime_ok, aime_trunc, aime_mean_tok, aime_wall, aime_res = 0, 0, 0.0, 0.0, []
            print("  AIME-10: skipped (SKIP_AIME=True)", flush=True)
        else:
            aime_rows = [json.loads(l) for l in open(r"E:\Projects\InferenceWork\sweep\data\aime2026.jsonl", encoding="utf-8") if l.strip()][:10]

            def eval_aime(iv):
                idx, row = iv
                exp = str(row["answer"]).strip()
                pid = f"aime2026-{row.get('id', idx+1):02d}"
                p = f"Solve this AIME problem. Put your final integer answer in \\boxed{{}}.\n\n{row['problem']}"
                c, r, tok, fin, dt = call_llm(tag, p, max_tokens=32768, temp=0.0)
                got = extract_aime_int((c or "") + "\n" + (r or ""))
                ok = got is not None and int(got) == int(exp)
                return {"id": pid, "ok": ok, "exp": exp, "got": got, "tok": tok, "finish": fin, "s": round(dt, 2)}

            t_a = time.perf_counter()
            with ThreadPoolExecutor(max_workers=2) as ex:
                aime_res = list(ex.map(eval_aime, enumerate(aime_rows)))
            aime_wall = round(time.perf_counter() - t_a, 2)
            aime_ok = sum(1 for x in aime_res if x["ok"])
            aime_trunc = sum(1 for x in aime_res if x["finish"] == "length")
            aime_mean_tok = round(sum(x["tok"] for x in aime_res) / len(aime_res), 1)
            print(f"  AIME-10: {aime_ok}/10 ({round(100*aime_ok/10, 1)}%) | trunc={aime_trunc} | mean_tok={aime_mean_tok} | wall={aime_wall}s", flush=True)

        result = {
            "tag": tag,
            "label": v["label"],
            "bookends_per_end": v["bookends_per_end"],
            "mxfp8_layer_count": len(v["mxfp8_layers"]),
            "mxfp8_layers": v["mxfp8_layers"],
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
            "aime10": {
                "passed": aime_ok, "total": 10, "pct": round(100 * aime_ok / 10, 1),
                "truncated": aime_trunc, "mean_tok": aime_mean_tok, "wall_s": aime_wall,
                "fails": [x["id"] for x in aime_res if not x["ok"]],
                "items": aime_res,
            },
        }
        out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    finally:
        stop_server(proc, log_f)


def main():
    unload_8081()
    try:
        all_results = []
        for v in VARIANTS:
            # Wait for pack file if C/D conversion is still running
            while not os.path.exists(v["pack"]):
                print(f"Waiting for {v['pack']} to finish converting...", flush=True)
                time.sleep(10)
            all_results.append(eval_variant(v))
        summary = {
            "base_quant": "Qwen4-35B-A3B UD-IQ1_S",
            "hardware": "Single RTX 5060 Ti 16 GB + 64 GB RAM (--kv nvfp4, 65536 ctx, 4 slots)",
            "variants": all_results,
        }
        (OUT_DIR / "iq1s_bookend_sweep.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n=== SWEEP COMPLETE ===", flush=True)
        for r in all_results:
            print(
                f"  {r['tag']}: {r['pack_gib']} GiB | GSM8K={r['gsm8k50']['passed']}/50 | "
                f"HE={r['humaneval50']['passed']}/50 | AIME10={r['aime10']['passed']}/10 (tok={r['aime10']['mean_tok']}) | "
                f"IFEval={r['ifeval']['passed']}/4 | 1s={r['throughput']['one_slot_tps']} t/s",
                flush=True,
            )
    finally:
        reload_8081()


if __name__ == "__main__":
    main()
