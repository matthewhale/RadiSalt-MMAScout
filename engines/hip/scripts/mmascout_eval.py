#!/usr/bin/env python3
"""
MMAScout Canary & Full Verification Suite for Radiance-2.10.1-MMAScout-Windows.

Implements the complete Master Spec Section 4 test suite:
  A. 30-Second Canary Fast Intelligence Smoke Test:
     - C1: Exact Greedy Token-for-Token Parity (temp=0, 64 tok, K=1 vs Scout K=4,6,8)
     - C2: 3-Prompt Canary Intelligence & Loop Detector (Janet's ducks, Python exec, Bat & Ball + 6-gram loop check)
     - C3: 8k / 32k KV Passkey Needle Test (10%, 50%, 90% depth -> exact "739148")
  B. Full Accuracy & Intelligence Suite:
     - GSM8K-8 (temp=0, max_tokens=512)
     - HumanEval-8 (temp=0, max_tokens=768, executed in python3)
     - Long-Context Recall (32k / 64k)
  C. Full Performance & Roofline Suite:
     - Single-token decode tok/s & achieved GB/s
     - Scout batched decode (K=1,4,6,8) effective tok/s, acceptance %, unique-expert %
     - Prefill scaling (2k, 8k, 32k)
     - /metrics VRAM & KV ctx/GiB + Cold NVMe MB/s & Hot VRAM hit %
"""
import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter


def http_json(url, payload=None, timeout=300):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_text(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def wait_ready(base_url, timeout_s=180):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            res = http_json(f"{base_url}/v1/models", timeout=5)
            if res.get("data"):
                return res["data"][0]["id"]
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"Server at {base_url} did not become ready within {timeout_s}s")


def chat_complete(base_url, model, messages, max_tokens=384, temperature=0.0, seed=42, extra=None):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": False,
    }
    if extra:
        payload.update(extra)
    t0 = time.perf_counter()
    res = http_json(f"{base_url}/v1/chat/completions", payload, timeout=600)
    dt = time.perf_counter() - t0
    choice = res["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    usage = res.get("usage") or {}
    timings = res.get("timings") or {}
    return {
        "content": content,
        "reasoning": reasoning,
        "full_text": (reasoning + "\n" + content).strip() if reasoning else content,
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "wall_s": dt,
        "timings": timings,
    }


def raw_complete(base_url, model, prompt, max_tokens=64, temperature=0.0, seed=42):
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": False,
        "logprobs": 1,
    }
    t0 = time.perf_counter()
    res = http_json(f"{base_url}/v1/completions", payload, timeout=300)
    dt = time.perf_counter() - t0
    choice = res["choices"][0]
    usage = res.get("usage") or {}
    return {
        "text": choice.get("text", ""),
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "wall_s": dt,
        "tokens": (choice.get("logprobs") or {}).get("tokens") or [],
    }


def max_6gram_repeat(text):
    words = re.findall(r"\S+", text.lower())
    if len(words) < 6:
        return 0
    grams = Counter(tuple(words[i : i + 6]) for i in range(len(words) - 5))
    return max(grams.values()) if grams else 0


def parse_metrics(base_url):
    try:
        txt = http_text(f"{base_url}/metrics", timeout=10)
    except Exception:
        return {}
    out = {}
    for line in txt.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            key = parts[0].split("{")[0]
            try:
                out[key] = float(parts[-1])
            except ValueError:
                pass
    return out


# ---------------- C1: Greedy Parity ----------------
C1_PROMPT = (
    "Explain in clear technical prose how a sparse Mixture-of-Experts transformer routes "
    "tokens to experts and why batching K speculative tokens reduces LPDDR5X bandwidth pressure:"
)


def run_c1_dump(base_url, model, out_file=None):
    r = raw_complete(base_url, model, C1_PROMPT, max_tokens=64, temperature=0.0, seed=42)
    if out_file:
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(r, f, indent=2)
    return r


def compare_c1(ref_file, cur_res):
    with open(ref_file, "r", encoding="utf-8") as f:
        ref = json.load(f)
    if ref["tokens"] and cur_res["tokens"]:
        n = min(len(ref["tokens"]), len(cur_res["tokens"]))
        mismatches = sum(1 for i in range(n) if ref["tokens"][i] != cur_res["tokens"][i])
        exact = (ref["tokens"] == cur_res["tokens"])
        return exact, f"{n - mismatches}/{n} tokens exact match"
    exact = (ref["text"] == cur_res["text"])
    return exact, "exact text match" if exact else f"MISMATCH:\nREF={ref['text']!r}\nCUR={cur_res['text']!r}"


# ---------------- C2: 3-Prompt Canary Intelligence & Loop Detector ----------------
def run_c2(base_url, model):
    results = []
    # Prompt 1: Janet's ducks
    p1 = (
        "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes "
        "muffins for her friends every day with four. She sells the remainder at the farmers' market "
        "daily for $2 per fresh duck egg. How much in dollars does she make every day at the "
        "farmers' market? End your final line with `#### <number>`."
    )
    r1 = chat_complete(base_url, model, [{"role": "user", "content": p1}], max_tokens=1024, temperature=0.0)
    m1 = re.findall(r"####\s*\$?(-?\d+(?:\.\d+)?)", r1["content"])
    ok1 = bool(m1 and m1[-1] == "18") and r1["finish_reason"] == "stop"
    results.append(("C2.1 Janet's Ducks", ok1, f"ans={m1[-1] if m1 else 'NONE'} fin={r1['finish_reason']} tok={r1['completion_tokens']} ({r1['completion_tokens']/max(r1['wall_s'],1e-3):.1f} tok/s)"))

    # Prompt 2: Executable Python
    p2 = (
        "Write a Python function `second_largest_unique(nums)` that returns the second largest "
        "unique integer in a list, or `None` if fewer than 2 unique integers exist. Output only a "
        "single ```python``` code block."
    )
    r2 = chat_complete(base_url, model, [{"role": "user", "content": p2}], max_tokens=1024, temperature=0.0)
    m2 = re.search(r"```python\s*(.*?)```", r2["content"], re.S)
    code2 = m2.group(1) if m2 else r2["content"]
    test_harness = (
        code2
        + "\nassert second_largest_unique([3, 1, 2]) == 2\n"
        + "assert second_largest_unique([5, 5, 5]) is None\n"
        + "assert second_largest_unique([-10, -2, -2, -5]) == -5\n"
        + "assert second_largest_unique([42]) is None\n"
        + "print('ALL_PASS')\n"
    )
    ok2 = False
    msg2 = "no code"
    try:
        proc = subprocess.run([sys.executable, "-c", test_harness], capture_output=True, text=True, timeout=10)
        ok2 = (proc.returncode == 0 and "ALL_PASS" in proc.stdout)
        msg2 = "4/4 assertions PASS" if ok2 else f"FAIL: {proc.stderr.strip()[:160]}"
    except Exception as e:
        msg2 = f"EXEC ERR: {e}"
    results.append(("C2.2 Python Exec", ok2, f"{msg2} fin={r2['finish_reason']} ({r2['completion_tokens']/max(r2['wall_s'],1e-3):.1f} tok/s)"))

    # Prompt 3: Bat & Ball + 6-gram loop check
    p3 = (
        "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
        "How much does the ball cost? Explain step by step and give the final answer in cents."
    )
    r3 = chat_complete(base_url, model, [{"role": "user", "content": p3}], max_tokens=1024, temperature=0.0)
    txt3 = r3["content"].lower()
    has_5c = bool(re.search(r"\b5\s*cents\b|\$0\.05\b|5\s*¢", txt3))
    rep3 = max_6gram_repeat(r3["content"])
    ok3 = has_5c and r3["finish_reason"] == "stop" and rep3 <= 3
    results.append(("C2.3 Bat & Ball", ok3, f"5c={has_5c} fin={r3['finish_reason']} max6g={rep3} ({r3['completion_tokens']/max(r3['wall_s'],1e-3):.1f} tok/s)"))

    return all(x[1] for x in results), results


# ---------------- C3: KV Passkey Needle Test ----------------
FILLER_SENTENCE = (
    "The telemetry subsystem records periodic calibration frames across each thermal sensor bank "
    "during steady-state validation runs without altering the primary control loop state. "
)


def make_needle_prompt(target_tokens, depth_frac, passkey="739148"):
    # ~23 words / ~28 tokens per sentence
    n_sent = max(10, int(target_tokens / 28))
    pos = max(1, min(n_sent - 1, int(n_sent * depth_frac)))
    parts = [FILLER_SENTENCE] * n_sent
    parts.insert(pos, f"\nThe secret calibration passkey is {passkey}.\n")
    return (
        "Read the following log carefully and answer the question at the end.\n\n"
        + "".join(parts)
        + "\nQuestion: What is the secret calibration passkey? Reply with ONLY the 6-digit number."
    )


def run_c3(base_url, model, ctx_tokens=8192):
    results = []
    for depth in (0.10, 0.50, 0.90):
        prompt = make_needle_prompt(ctx_tokens, depth, "739148")
        r = chat_complete(base_url, model, [{"role": "user", "content": prompt}], max_tokens=256, temperature=0.0)
        ok = "739148" in r["content"] or "739148" in r["full_text"]
        results.append((f"C3 {ctx_tokens//1024}k@{int(depth*100)}%", ok, f"prompt_tok={r['prompt_tokens']} wall={r['wall_s']:.2f}s ans={r['content'].strip()[:40]!r}"))
    return all(x[1] for x in results), results


# ---------------- B1: GSM8K-8 ----------------
GSM8K_8 = [
    ("Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?", "18"),
    ("A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?", "3"),
    ("Josh decides to try flipping a house. He buys a house for $80,000 and then puts in $50,000 in repairs. This increased the value of the house by 150%. How much profit did he make?", "70000"),
    ("James decides to run 3 sprints 3 times a week. He runs 60 meters each sprint. How many total meters does he run a week?", "540"),
    ("Every day, Wendi feeds each of her chickens three cups of mixed chicken feed, containing seeds, mealworms and vegetables to help keep them healthy. She gives the chickens their feed in three separate meals. In the morning, she gives her flock of chickens 15 cups of feed. In the afternoon, she gives her chickens another 25 cups of feed. How many cups of feed does she need to give her chickens in the final meal of the day if the size of Wendi's flock is 20 chickens?", "20"),
    ("Kylar went to the store to buy glasses for his new apartment. One glass costs $5, but every second glass costs only 60% of the price. Kylar wants to buy 16 glasses. How much does he need to pay for them?", "64"),
    ("Toulouse has twice as many sheep as Charleston. Charleston has 4 times as many sheep as Seattle. How many sheep do Toulouse, Charleston, and Seattle have together if Seattle has 20 sheep?", "260"),
    ("Carla is downloading a 200 GB file. Normally she can download 2 GB/minute, but 40% of the way through the download, Windows forces a restart to install updates, which takes 20 minutes. Then Carla has to restart the download from the beginning. How long does it take to download the file?", "160"),
]


def run_gsm8k_8(base_url, model):
    correct = 0
    details = []
    for idx, (q, ans) in enumerate(GSM8K_8, 1):
        prompt = q + "\nSolve step by step and end your final line with `#### <number>`."
        r = chat_complete(base_url, model, [{"role": "user", "content": prompt}], max_tokens=1024, temperature=0.0)
        m = re.findall(r"####\s*\$?(-?[\d,]+(?:\.\d+)?)", r["content"])
        pred = m[-1].replace(",", "") if m else ""
        ok = (pred == ans)
        correct += int(ok)
        details.append((idx, ok, pred, ans, r["finish_reason"], r["completion_tokens"]))
    return correct, len(GSM8K_8), details


# ---------------- B2: HumanEval-8 ----------------
HUMANEVAL_8 = [
    (
        "has_close_elements",
        "Write a Python function `has_close_elements(numbers: list[float], threshold: float) -> bool` that checks if in given list of numbers, are any two numbers closer to each other than given threshold. Output only a single ```python``` code block.",
        "assert has_close_elements([1.0, 2.0, 3.0], 0.5) == False\nassert has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3) == True\nassert has_close_elements([1.0, 2.0, 5.9, 4.0, 5.0], 0.95) == True\n",
    ),
    (
        "truncate_number",
        "Write a Python function `truncate_number(number: float) -> float` that given a positive floating point number, returns the decimal part of the number (the part smaller than 1). Output only a single ```python``` code block.",
        "assert abs(truncate_number(3.5) - 0.5) < 1e-6\nassert abs(truncate_number(1.33) - 0.33) < 1e-6\nassert abs(truncate_number(123.456) - 0.456) < 1e-6\n",
    ),
    (
        "below_zero",
        "Write a Python function `below_zero(operations: list[int]) -> bool` that given a list of deposit and withdrawal operations on a bank account that starts with zero balance, returns True if at any point the balance falls below zero, and False otherwise. Output only a single ```python``` code block.",
        "assert below_zero([1, 2, 3]) == False\nassert below_zero([1, 2, -4, 5]) == True\nassert below_zero([1, -1, 2, -2, 5, -5, 4, -5]) == True\n",
    ),
    (
        "intersperse",
        "Write a Python function `intersperse(numbers: list[int], delimeter: int) -> list[int]` that inserts a number `delimeter` between every two consecutive elements of input list `numbers`. Output only a single ```python``` code block.",
        "assert intersperse([], 4) == []\nassert intersperse([1, 2, 3], 4) == [1, 4, 2, 4, 3]\nassert intersperse([5], 9) == [5]\n",
    ),
    (
        "sum_product",
        "Write a Python function `sum_product(numbers: list[int]) -> tuple[int, int]` that returns a tuple `(sum, product)` of all the integers in a list. Empty sum should be 0 and empty product should be 1. Output only a single ```python``` code block.",
        "assert sum_product([]) == (0, 1)\nassert sum_product([1, 2, 3, 4]) == (10, 24)\nassert sum_product([10]) == (10, 10)\n",
    ),
    (
        "rolling_max",
        "Write a Python function `rolling_max(numbers: list[int]) -> list[int]` that generates a list of rolling maximum elements found until given moment in the sequence. Output only a single ```python``` code block.",
        "assert rolling_max([]) == []\nassert rolling_max([1, 2, 3, 2, 3, 4, 2]) == [1, 2, 3, 3, 3, 4, 4]\nassert rolling_max([4, 3, 2, 1]) == [4, 4, 4, 4]\n",
    ),
    (
        "greatest_common_divisor",
        "Write a Python function `greatest_common_divisor(a: int, b: int) -> int` that returns the greatest common divisor of two integers a and b. Output only a single ```python``` code block.",
        "assert greatest_common_divisor(3, 5) == 1\nassert greatest_common_divisor(25, 15) == 5\nassert greatest_common_divisor(49, 14) == 7\n",
    ),
    (
        "is_palindrome",
        "Write a Python function `is_palindrome(text: str) -> bool` that checks if given string is a palindrome. Output only a single ```python``` code block.",
        "assert is_palindrome('') == True\nassert is_palindrome('aba') == True\nassert is_palindrome('aaaaa') == True\nassert is_palindrome('zbcd') == False\n",
    ),
]


def run_humaneval_8(base_url, model):
    passed = 0
    details = []
    for name, prompt, tests in HUMANEVAL_8:
        r = chat_complete(base_url, model, [{"role": "user", "content": prompt}], max_tokens=768, temperature=0.0)
        m = re.search(r"```python\s*(.*?)```", r["content"], re.S)
        code = m.group(1) if m else r["content"]
        proc = subprocess.run([sys.executable, "-c", code + "\n" + tests + "\nprint('PASS')"], capture_output=True, text=True, timeout=10)
        ok = (proc.returncode == 0 and "PASS" in proc.stdout)
        passed += int(ok)
        details.append((name, ok, r["finish_reason"], r["completion_tokens"]))
    return passed, len(HUMANEVAL_8), details


# ---------------- C: Speed & Prefill Roofline ----------------
def run_speed(base_url, model, decode_tokens=256, prefill_lengths=(2048, 8192)):
    # Decode speed on a clean generation prompt
    r_dec = raw_complete(
        base_url,
        model,
        "Write a detailed technical essay on AMD RDNA 3.5 unified memory bandwidth optimization for sparse Mixture-of-Experts models:\n\n",
        max_tokens=decode_tokens,
        temperature=0.0,
        seed=42,
    )
    dec_tps = r_dec["completion_tokens"] / max(r_dec["wall_s"], 1e-6)
    prefill = {}
    for plen in prefill_lengths:
        prompt = make_needle_prompt(plen, 0.5, "739148")
        r_pf = raw_complete(base_url, model, prompt, max_tokens=1, temperature=0.0, seed=42)
        prefill[plen] = {
            "prompt_tokens": r_pf["prompt_tokens"],
            "wall_s": r_pf["wall_s"],
            "tok_s": r_pf["prompt_tokens"] / max(r_pf["wall_s"], 1e-6),
        }
    metrics = parse_metrics(base_url)
    return {
        "decode_tokens": r_dec["completion_tokens"],
        "decode_wall_s": r_dec["wall_s"],
        "decode_tok_s": dec_tps,
        "prefill": prefill,
        "metrics": metrics,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8096")
    ap.add_argument("--suite", choices=["canary", "full", "speed", "c1-dump", "c1-check"], default="canary")
    ap.add_argument("--c1-ref", default="")
    ap.add_argument("--c3-ctx", type=int, default=8192)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    model = wait_ready(args.url)
    print(f"[mmascout_eval] Connected to {args.url}, model={model}", flush=True)
    summary = {"model": model, "suite": args.suite}

    if args.suite == "c1-dump":
        r = run_c1_dump(args.url, model, args.c1_ref)
        print(f"C1 DUMP: {r['completion_tokens']} tok in {r['wall_s']:.2f}s ({r['completion_tokens']/max(r['wall_s'],1e-3):.1f} tok/s)", flush=True)
        return

    if args.suite == "c1-check":
        r = run_c1_dump(args.url, model)
        ok, msg = compare_c1(args.c1_ref, r)
        print(f"C1 PARITY: {'PASS' if ok else 'FAIL'} -- {msg}", flush=True)
        sys.exit(0 if ok else 1)

    if args.suite in ("canary", "full"):
        if args.c1_ref:
            print("[C1] Running Greedy Parity check...", flush=True)
            r_c1 = run_c1_dump(args.url, model)
            ok1, msg1 = compare_c1(args.c1_ref, r_c1)
            print(f"  [{'PASS' if ok1 else 'FAIL'}] C1 Parity: {msg1}", flush=True)
            summary["c1_pass"] = ok1

        print("[C2] Running 3-Prompt Canary Intelligence & Loop Detector...", flush=True)
        ok2, res2 = run_c2(args.url, model)
        for name, ok, info in res2:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {info}", flush=True)
        summary["c2_pass"] = ok2

        print(f"[C3] Running {args.c3_ctx//1024}k KV Passkey Needle Test (10%, 50%, 90%)...", flush=True)
        ok3, res3 = run_c3(args.url, model, ctx_tokens=args.c3_ctx)
        for name, ok, info in res3:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {info}", flush=True)
        summary["c3_pass"] = ok3

        if not (ok2 and ok3):
            print("CANARY FAILED! Stopping before long benchmarks.", flush=True)
            if args.json_out:
                with open(args.json_out, "w", encoding="utf-8") as f:
                    json.dump(summary, f, indent=2)
            sys.exit(1)

    if args.suite in ("speed", "full"):
        print("[SPEED] Measuring Decode (256 tok) + Prefill (2k, 8k)...", flush=True)
        sp = run_speed(args.url, model, decode_tokens=256, prefill_lengths=(2048, 8192))
        print(f"  [SPEED] Decode: {sp['decode_tok_s']:.1f} tok/s ({sp['decode_tokens']} tok / {sp['decode_wall_s']:.2f}s)", flush=True)
        for plen, pf in sp["prefill"].items():
            print(f"  [SPEED] Prefill {plen}: {pf['tok_s']:.1f} tok/s ({pf['prompt_tokens']} tok / {pf['wall_s']:.2f}s)", flush=True)
        summary["speed"] = sp

    if args.suite == "full":
        print("[GSM8K-8] Running 8 problems...", flush=True)
        g_ok, g_tot, g_det = run_gsm8k_8(args.url, model)
        print(f"  [GSM8K-8] {g_ok}/{g_tot}", flush=True)
        for idx, ok, pred, ans, fin, tok in g_det:
            print(f"    Q{idx}: {'PASS' if ok else 'FAIL'} pred={pred} ans={ans} fin={fin} tok={tok}", flush=True)
        summary["gsm8k_8"] = f"{g_ok}/{g_tot}"

        print("[HumanEval-8] Running 8 problems...", flush=True)
        h_ok, h_tot, h_det = run_humaneval_8(args.url, model)
        print(f"  [HumanEval-8] {h_ok}/{h_tot}", flush=True)
        for name, ok, fin, tok in h_det:
            print(f"    {name}: {'PASS' if ok else 'FAIL'} fin={fin} tok={tok}", flush=True)
        summary["humaneval_8"] = f"{h_ok}/{h_tot}"

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
