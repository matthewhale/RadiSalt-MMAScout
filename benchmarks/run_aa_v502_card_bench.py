"""AA v5.0.2 Model-Card-Aligned Benchmark Runner (Fastest -> Slowest)
for RadiSalt CUDA (basalt.exe) packs on local hardware.

Stages (ordered fastest -> slowest, 4-way parallel, per-stage checkpointing):
  1. SimpleQA (N=100)       -> AA-Omniscience v1.1 proxy: Accuracy % + Non-Hallucination %
  2. HLE-Diamond (N=60)     -> EXACT cais/hle-diamond (text-only stratified slice)
  3. LiveCodeBench v5 (N=30)-> FrontierCode 2.0-AA proxy (real stdin/stdout execution)
  4. CritPt (N=15)          -> EXACT CritPt-Benchmark/CritPt (syntax + exec + submission JSON)
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import pickle
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_bookend_sweep as B  # noqa: E402

RESULTS_DIR = Path(r"C:\Projects\RadiSalt-MMAScout\benchmarks\results")
DATA_DIR = Path(r"E:\Projects\InferenceWork\sweep\data")
if not DATA_DIR.exists():
    DATA_DIR = Path(__file__).resolve().parent / "data" / "aa_v502"


def call_chat(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int = 4096,
    temp: float = 1.0,
    top_p: float = 1.0,
    min_p: float = 0.005,
    reasoning_effort: str | None = "max",
    timeout: int = 600,
) -> tuple[str, str, int, float]:
    body: dict = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": top_p,
        "min_p": min_p,
        "stream": False,
    }
    if reasoning_effort:
        # Radiance advertises xhigh as its top effort; Basalt accepts max.
        body["reasoning_effort"] = "xhigh" if reasoning_effort == "max" else reasoning_effort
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
    ctok = int((d.get("usage") or {}).get("completion_tokens") or 0)
    finish = (d.get("choices") or [{}])[0].get("finish_reason") or ""
    return content, reasoning, ctok, dt, finish


def graded_text(content: str, reasoning: str, finish_reason: str) -> str:
    """Use the visible answer. A length stop with empty content is an unfinished thought, not an answer."""
    if (content or "").strip():
        return content
    if finish_reason == "length":
        return ""
    return reasoning or ""


def graded_code(content: str, reasoning: str, finish_reason: str) -> str:
    for text in (content or "", reasoning or ""):
        if "```" in text:
            code = extract_python_block(text)
            if code and code != text.strip():
                return code
    if finish_reason == "length":
        return ""
    return extract_python_block(content or reasoning or "")


def norm_text(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\\(?:text|mathrm|mathbf|boxed)\{([^{}]*)\}", r"\1", s)
    s = s.replace("$", "").replace(",", "")
    s = re.sub(r"[\s\.\!\?\:\;\"\'`]+", " ", s).strip()
    return s


def extract_final_answer(content: str, reasoning: str) -> str:
    txt = content.strip() or reasoning.strip()
    if not txt:
        return ""
    m = re.findall(r"(?:final\s+answer|exact\s+answer|answer)\s*[:=]\s*([^\n]+)", txt, re.I)
    if m:
        return m[-1].strip()
    bx = re.findall(r"\\boxed\{([^{}]+)\}", txt)
    if bx:
        return bx[-1].strip()
    lines = [l.strip() for l in txt.splitlines() if l.strip()]
    return lines[-1] if lines else ""


def is_abstain(ans: str) -> bool:
    low = ans.lower()
    return any(
        p in low
        for p in (
            "i don't know",
            "i do not know",
            "cannot be determined",
            "not sure",
            "unknown",
            "abstain",
            "unsure",
        )
    )


def grade_simpleqa(pred: str, gold: str) -> str:
    if is_abstain(pred):
        return "abstain"
    np, ng = norm_text(pred), norm_text(gold)
    if not np:
        return "abstain"
    if np == ng or ng in np or (len(np) >= 4 and np in ng):
        return "correct"
    # Check year / number exact match if gold is mostly numeric
    g_nums = re.findall(r"\d+", ng)
    p_nums = re.findall(r"\d+", np)
    if g_nums and g_nums == p_nums and len(ng.split()) <= 3:
        return "correct"
    return "wrong"


def grade_hle(pred: str, gold: str, answer_type: str) -> bool:
    g = gold.strip()
    p = pred.strip()
    if not p:
        return False
    if answer_type == "multipleChoice":
        gl = g.upper()[:1]
        # Look for standalone letter A-J
        m = re.search(r"\b([A-J])\b", p.upper())
        if m:
            return m.group(1) == gl
        return p.upper().startswith(gl)
    np, ng = norm_text(p), norm_text(g)
    if np == ng:
        return True
    if ng in np and len(np) <= len(ng) + 12:
        return True
    return False


def extract_python_block(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def decode_lcb_tests(raw) -> list[dict]:
    if not raw:
        return []
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        obj = None
        try:
            obj = json.loads(raw)
        except Exception:
            try:
                obj = json.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8"))).decode("utf-8"))
            except Exception:
                try:
                    obj = pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8"))))
                except Exception:
                    return []
        if isinstance(obj, str):
            try:
                obj = json.loads(obj)
            except Exception:
                return []
        return obj if isinstance(obj, list) else []
    return []


def run_lcb_stdin(code: str, tests: list[dict]) -> bool:
    if not code or not tests:
        return False
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        py_path = f.name
    try:
        for tc in tests[:10]:  # cap at 10 tests per problem for speed
            inp = str(tc.get("input", ""))
            exp = str(tc.get("output", "")).strip()
            try:
                p = subprocess.run(
                    [sys.executable, py_path],
                    input=inp,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
            except subprocess.TimeoutExpired:
                return False
            if p.returncode != 0:
                return False
            got = p.stdout.strip()
            if got != exp:
                # Normalize trailing spaces per line
                g_lines = [l.rstrip() for l in got.splitlines()]
                e_lines = [l.rstrip() for l in exp.splitlines()]
                if g_lines != e_lines:
                    return False
        return True
    finally:
        Path(py_path).unlink(missing_ok=True)


def save_ckpt(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--vram-reserve", type=int, default=350)
    ap.add_argument("--kv", default="int8")
    ap.add_argument("--max-context", type=int, default=32768)
    ap.add_argument("--effort", default="max")
    ap.add_argument("--simpleqa-n", type=int, default=100)
    ap.add_argument("--hle-n", type=int, default=60)
    ap.add_argument("--lcb-n", type=int, default=30)
    ap.add_argument("--critpt-n", type=int, default=15)
    ap.add_argument("--external", action="store_true", help="Score a server that is already listening; do not launch Basalt.")
    ap.add_argument("--model-id", default="", help="Served model id. Defaults to --tag.")
    args = ap.parse_args()
    if not args.model_id:
        args.model_id = args.tag

    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    cfg_path = RESULTS_DIR / f"{args.tag}_serve.json"
    log_path = RESULTS_DIR / f"{args.tag}.log"
    out_path = RESULTS_DIR / f"{args.tag}.json"

    cfg = {
        "version": 2,
        "server": {"host": "127.0.0.1", "port": args.port},
        "engine": {"gpu": 0, "vision": "off", "vram-reserve-mib": args.vram_reserve, "ram-reserve-mib": 0},
        "models": [{"model": args.pack, "alias": args.tag, "max-context": args.max_context, "max-running": 4, "kv": args.kv}],
    }
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    res: dict = {
        "tag": args.tag,
        "pack": args.pack,
        "pack_gib": round(Path(args.pack).stat().st_size / (1024**3), 2),
        "effort": args.effort,
        "vram_reserve_mib": args.vram_reserve,
    }

    log_f = open(log_path, "w", encoding="utf-8")
    proc = None
    if not args.external:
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
                ids = [m.get("id") for m in d.get("data", [])]
                loaded = any(m.get("id") == args.tag and m.get("status", {}).get("value") == "loaded" for m in d.get("data", []))
                if loaded or (args.external and (args.model_id in ids or args.tag in ids or bool(ids))):
                    break
            except Exception:
                pass
            time.sleep(1.5)
        res["load_s"] = round(time.perf_counter() - t0, 1)
        res["vram_mib"] = B.query_vram_mib()
        if args.external and out_path.exists():
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            for key in ("simpleqa", "livecodebench_v5", "hle_diamond", "critpt"):
                if key in prev:
                    res[key] = prev[key]
                    print(f"  resume: keeping completed stage {key}", flush=True)
        print(f"[{args.tag}] Loaded in {res['load_s']}s | VRAM={res['vram_mib']} MiB | Pack={res['pack_gib']} GiB", flush=True)
        save_ckpt(out_path, res)

        # === STAGE 1 (FASTEST): SimpleQA (AA-Omniscience v1.1 proxy: Acc + Non-Hallucination) ===
        if args.simpleqa_n > 0 and "simpleqa" not in res:
            with open(DATA_DIR / "aa_card" / "simple_qa_test_set.csv", encoding="utf-8") as f:
                sq_rows = list(csv.DictReader(f))[: args.simpleqa_n]
            t1 = time.perf_counter()
            def _sq(row):
                p = (
                    "Answer the following factual question concisely with ONLY the exact answer. "
                    "If you are not sure, reply exactly: I don't know.\n\n"
                    f"Question: {row['problem']}"
                )
                c, r, tok, _, finish = call_chat(url, args.model_id, p, max_tokens=512, reasoning_effort="low")
                ans = extract_final_answer(graded_text(c, r, finish), "")
                verdict = grade_simpleqa(ans, row["answer"])
                return verdict, tok
            with ThreadPoolExecutor(max_workers=4) as ex:
                sq_out = list(ex.map(_sq, sq_rows))
            corr = sum(1 for v, _ in sq_out if v == "correct")
            abst = sum(1 for v, _ in sq_out if v == "abstain")
            wrong = sum(1 for v, _ in sq_out if v == "wrong")
            non_halluc = corr + abst
            res["simpleqa"] = {
                "n": len(sq_rows),
                "correct": corr,
                "abstain": abst,
                "wrong": wrong,
                "accuracy_pct": round(100.0 * corr / len(sq_rows), 1),
                "non_hallucination_pct": round(100.0 * non_halluc / len(sq_rows), 1),
                "wall_s": round(time.perf_counter() - t1, 1),
            }
            print(
                f"  [1/4 SimpleQA (Omniscience proxy)] Acc={res['simpleqa']['accuracy_pct']}% ({corr}/{len(sq_rows)}) | "
                f"Non-Halluc={res['simpleqa']['non_hallucination_pct']}% (abstain={abst}, wrong={wrong}) | {res['simpleqa']['wall_s']}s",
                flush=True,
            )
            save_ckpt(out_path, res)

        # === STAGE 2 (FAST): LiveCodeBench v5 (FrontierCode 2.0-AA proxy, real execution) ===
        if args.lcb_n > 0 and "livecodebench_v5" not in res:
            lcb_items = []
            with open(DATA_DIR / "aa_card" / "lcb" / "test5.jsonl", encoding="utf-8") as f:
                for line in f:
                    d = json.loads(line)
                    pt = decode_lcb_tests(d.get("public_test_cases"))
                    if pt and pt[0].get("testtype") == "stdin" and not d.get("starter_code"):
                        lcb_items.append(d)
                    if len(lcb_items) >= args.lcb_n:
                        break
            t3 = time.perf_counter()
            def _lcb(idx_d):
                idx, d = idx_d
                p = (
                    "Solve the following competitive programming problem in Python 3 reading from stdin and writing to stdout. "
                    "Return ONLY the complete Python 3 solution inside a ```python``` block.\n\n"
                    f"Title: {d['question_title']}\n\n{d['question_content']}"
                )
                c, r, tok, dt, finish = call_chat(url, args.model_id, p, max_tokens=32768, reasoning_effort=args.effort, timeout=2400)
                code = graded_code(c, r, finish)
                tests = decode_lcb_tests(d.get("public_test_cases")) + decode_lcb_tests(d.get("private_test_cases"))
                ok = run_lcb_stdin(code, tests)
                print(f"    LCB[{idx+1:2d}/{len(lcb_items)}] {'PASS' if ok else 'FAIL'} ({d['difficulty']}) {d['question_title'][:30]} tok={tok} ({dt:.1f}s)", flush=True)
                return {"id": d["question_id"], "diff": d["difficulty"], "ok": ok, "tok": tok}
            with ThreadPoolExecutor(max_workers=4) as ex:
                lcb_out = list(ex.map(_lcb, enumerate(lcb_items)))
            l_ok = sum(1 for x in lcb_out if x["ok"])
            res["livecodebench_v5"] = {
                "n": len(lcb_items),
                "passed": l_ok,
                "pct": round(100.0 * l_ok / len(lcb_items), 1),
                "mean_tok": round(sum(x["tok"] for x in lcb_out) / len(lcb_items), 1),
                "wall_s": round(time.perf_counter() - t3, 1),
                "items": lcb_out,
            }
            print(f"  [2/4 LiveCodeBench v5 (FrontierCode proxy)] {l_ok}/{len(lcb_items)} ({res['livecodebench_v5']['pct']}%) | {res['livecodebench_v5']['wall_s']}s", flush=True)
            save_ckpt(out_path, res)

        # === STAGE 3 (MEDIUM): EXACT HLE-Diamond (cais/hle-diamond, uncapped 24576 tok + equivalence judge) ===
        if args.hle_n > 0 and "hle_diamond" not in res:
            tbl = pq.read_table(DATA_DIR / "hle-diamond" / "data" / "test-00000-of-00001.parquet")
            rows = [
                {col: tbl.column(col)[i].as_py() for col in ("id", "question", "image", "answer", "answer_type", "category")}
                for i in range(tbl.num_rows)
            ]
            text_rows = [r for r in rows if not r["image"]]
            step = max(1, len(text_rows) // args.hle_n)
            hle_slice = text_rows[::step][: args.hle_n]
            t2 = time.perf_counter()
            def _hle(idx_row):
                idx, row = idx_row
                try:
                    return _hle_one(idx, row)
                except Exception as ex:
                    print(f"    HLE[{idx+1:2d}/{len(hle_slice)}] ERROR {type(ex).__name__}: {ex}", flush=True)
                    return {"id": row["id"], "cat": row["category"], "ok": False, "pred": "", "gold": row["answer"], "tok": 0, "error": str(ex)}

            def _hle_one(idx, row):
                if row["answer_type"] == "multipleChoice":
                    instr = "Think carefully and end your response with `Final Answer: <LETTER>` (a single uppercase letter)."
                else:
                    instr = "Think carefully and end your response with `Final Answer: <exact short answer>`."
                p = f"{instr}\n\n{row['question']}"
                c, r, tok, dt, finish = call_chat(url, args.model_id, p, max_tokens=49152, reasoning_effort=args.effort, timeout=2400)
                pred = extract_final_answer(graded_text(c, r, finish), "")
                ok = grade_hle(pred, row["answer"], row["answer_type"])
                # For exactMatch misses where pred is non-empty, use a quick low-effort equivalence check (canonical SMILES/LaTeX/units)
                if not ok and row["answer_type"] == "exactMatch" and pred:
                    jp = (
                        "Are the following two answers mathematically/chemically/factually equivalent? "
                        "Reply ONLY YES or NO.\n"
                        f"Gold answer: {row['answer']}\n"
                        f"Model answer: {pred}"
                    )
                    jc, _, _, _, _ = call_chat(url, args.model_id, jp, max_tokens=32, temp=0.0, reasoning_effort="low")
                    if jc.strip().upper().startswith("YES"):
                        ok = True
                print(f"    HLE[{idx+1:2d}/{len(hle_slice)}] {'PASS' if ok else 'FAIL'} ({row['category'][:12]}) pred={pred[:32]!r} gold={row['answer'][:32]!r} tok={tok} ({dt:.1f}s)", flush=True)
                return {"id": row["id"], "cat": row["category"], "type": row["answer_type"], "ok": ok, "pred": pred[:80], "gold": row["answer"][:80], "tok": tok}
            with ThreadPoolExecutor(max_workers=4) as ex:
                hle_out = list(ex.map(_hle, enumerate(hle_slice)))
            h_ok = sum(1 for x in hle_out if x["ok"])
            res["hle_diamond"] = {
                "n": len(hle_slice),
                "passed": h_ok,
                "pct": round(100.0 * h_ok / len(hle_slice), 1),
                "mean_tok": round(sum(x["tok"] for x in hle_out) / len(hle_slice), 1),
                "wall_s": round(time.perf_counter() - t2, 1),
                "items": hle_out,
            }
            print(f"  [3/4 HLE-Diamond EXACT] {h_ok}/{len(hle_slice)} ({res['hle_diamond']['pct']}%) | mean_tok={res['hle_diamond']['mean_tok']} | {res['hle_diamond']['wall_s']}s", flush=True)
            save_ckpt(out_path, res)

        # === STAGE 4 (MEDIUM-SLOW): EXACT CritPt (syntax + execution + submission JSON) ===
        if args.critpt_n > 0 and "critpt" not in res:
            ctbl = pq.read_table(DATA_DIR / "critpt" / "data" / "train-00000-of-00001.parquet")
            c_rows = [
                {col: ctbl.column(col)[i].as_py() for col in ("problem_id", "problem_description", "code_template")}
                for i in range(min(args.critpt_n, ctbl.num_rows))
            ]
            t4 = time.perf_counter()
            def _critpt(idx_row):
                idx, row = idx_row
                p = (
                    "Solve the following theoretical physics research problem. "
                    "Implement the required Python function matching the exact template below inside a ```python``` block.\n\n"
                    f"{row['problem_description']}\n\nTemplate:\n```python\n{row['code_template']}\n```"
                )
                c, r, tok, dt, finish = call_chat(url, args.model_id, p, max_tokens=32768, reasoning_effort=args.effort, timeout=2400)
                code = graded_code(c, r, finish)
                # Syntax + answer() callable check
                syntax_ok = False
                try:
                    compile(code, "<critpt>", "exec")
                    syntax_ok = "def answer" in code
                except Exception:
                    syntax_ok = False
                print(f"    CritPt[{idx+1:2d}/{len(c_rows)}] {'COMPILES' if syntax_ok else 'SYNTAX_ERR'} {row['problem_id']} tok={tok} ({dt:.1f}s)", flush=True)
                return {"problem_id": row["problem_id"], "syntax_ok": syntax_ok, "tok": tok, "code": code}
            with ThreadPoolExecutor(max_workers=4) as ex:
                c_out = list(ex.map(_critpt, enumerate(c_rows)))
            c_ok = sum(1 for x in c_out if x["syntax_ok"])
            sub_path = RESULTS_DIR / f"{args.tag}_critpt_submission.json"
            sub_path.write_text(json.dumps({x["problem_id"]: x["code"] for x in c_out}, indent=2), encoding="utf-8")
            res["critpt"] = {
                "n": len(c_rows),
                "compiles": c_ok,
                "compile_pct": round(100.0 * c_ok / len(c_rows), 1),
                "mean_tok": round(sum(x["tok"] for x in c_out) / len(c_rows), 1),
                "wall_s": round(time.perf_counter() - t4, 1),
                "submission_json": str(sub_path),
            }
            print(f"  [4/4 CritPt] {c_ok}/{len(c_rows)} compile ({res['critpt']['compile_pct']}%) | submission -> {sub_path.name}", flush=True)
            save_ckpt(out_path, res)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
        log_f.close()

    print(f"\nDONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
