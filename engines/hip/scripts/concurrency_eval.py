"""Concurrency and shared-prefix KV probe for MMAScout-Strix-Halo."""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

PORT = int(os.environ.get("MMASCOUT_PORT", "8096"))
MODEL = os.environ.get("MMASCOUT_MODEL", "mmascout-qwen4-k8v4-k7")
OUT = os.environ.get(
    "MMASCOUT_CONC_OUT",
    r"C:\Projects\MMAScout-Strix-Halo\benches\concurrency-mmascout-qwen4-k8v4-k7.json",
)


def get(path: str, timeout: int = 30):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def chat(prompt: str, max_tokens: int, timeout: int = 1800):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read())
    except Exception as exc:
        return {"ok": False, "error": str(exc), "wall_s": round(time.perf_counter() - t0, 2)}
    wall = time.perf_counter() - t0
    choice = data["choices"][0]
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    out_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    prompt_n = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
    return {
        "ok": True,
        "wall_s": round(wall, 2),
        "prompt_n": prompt_n,
        "out_n": out_n,
        "finish": choice.get("finish_reason"),
        "text": (choice.get("message") or {}).get("content") or "",
    }


def metric(text: str, name: str) -> float:
    for line in text.splitlines():
        if line.startswith(name + " ") or line.startswith(name + "{"):
            try:
                return float(line.rsplit(" ", 1)[-1])
            except ValueError:
                return 0.0
    return 0.0


def run_parallel(prompts, max_tokens):
    t0 = time.perf_counter()
    rows = [None] * len(prompts)
    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        fut = {pool.submit(chat, p, max_tokens): i for i, p in enumerate(prompts)}
        for f in as_completed(fut):
            rows[fut[f]] = f.result()
    wall = time.perf_counter() - t0
    ok = [r for r in rows if r and r.get("ok")]
    out_n = sum(r["out_n"] for r in ok)
    return {
        "n": len(prompts),
        "ok": len(ok),
        "fail": len(prompts) - len(ok),
        "wall_s": round(wall, 2),
        "out_tokens": out_n,
        "aggregate_tok_s": round(out_n / wall, 2) if wall > 0 else 0.0,
        "rows": rows,
    }


def main():
    models = json.loads(get("/v1/models"))
    info = models["data"][0]
    print(
        f"MODEL {info['id']} max_model_len={info.get('max_model_len')} state={info.get('state')}",
        flush=True,
    )

    shared = (
        "Shared prefix for the concurrency probe. "
        + ("The cache line stays identical across sessions. " * 420)
    )
    extended = shared + (
        " Added continuation that later threads can match. " * 80
    )
    print("\n=== CONTEXT PROBE ===", flush=True)
    long_prompt = ("Context probe token block. " * 12000) + "\nReply with the single word READY."
    ctx = chat(long_prompt, 16, timeout=1800)
    print(
        f"long prompt ok={ctx.get('ok')} prompt_n={ctx.get('prompt_n')} out_n={ctx.get('out_n')} "
        f"finish={ctx.get('finish')} wall={ctx.get('wall_s')}s err={ctx.get('error')}",
        flush=True,
    )

    unique_runs = []
    print("\n=== UNIQUE PROMPTS, NO SHARED PREFIX ===", flush=True)
    for n in (1, 2, 4, 8):
        prompts = [
            f"Unique session {i}. Count from 1 to 40, one number per line. Session tag {i}-{time.time_ns()}."
            for i in range(n)
        ]
        result = run_parallel(prompts, 96)
        unique_runs.append(result)
        print(
            f"unique n={n} ok={result['ok']}/{n} wall={result['wall_s']}s "
            f"out={result['out_tokens']} agg={result['aggregate_tok_s']} tok/s",
            flush=True,
        )
        if result["fail"]:
            for i, row in enumerate(result["rows"]):
                if not row.get("ok"):
                    print(f"  fail[{i}] {row.get('error')}", flush=True)
            break

    print("\n=== SHARED PREFIX WARMUP ===", flush=True)
    before = get("/metrics")
    warm = chat(shared + "\nReply with the single word WARM.", 8)
    print(
        f"warmup ok={warm.get('ok')} prompt_n={warm.get('prompt_n')} wall={warm.get('wall_s')}s",
        flush=True,
    )

    shared_runs = []
    print("\n=== SHARED PREFIX, PARALLEL SESSIONS ===", flush=True)
    for n in (2, 4, 8):
        hits_before = metric(get("/metrics"), "vllm:prefix_cache_hits_total")
        prompts = [
            shared + f"\nSession {i}: reply with the single word SHARE{i}."
            for i in range(n)
        ]
        result = run_parallel(prompts, 16)
        hits_after = metric(get("/metrics"), "vllm:prefix_cache_hits_total")
        result["prefix_hits_delta"] = hits_after - hits_before
        shared_runs.append(result)
        print(
            f"shared n={n} ok={result['ok']}/{n} wall={result['wall_s']}s "
            f"out={result['out_tokens']} agg={result['aggregate_tok_s']} tok/s "
            f"prefix_hits_delta={result['prefix_hits_delta']:.0f}",
            flush=True,
        )
        if result["fail"]:
            for i, row in enumerate(result["rows"]):
                if not row.get("ok"):
                    print(f"  fail[{i}] {row.get('error')}", flush=True)
            break

    print("\n=== SHARED PREFIX ADDED TO, THEN MATCHED BY ANOTHER THREAD ===", flush=True)
    hits_before = metric(get("/metrics"), "vllm:prefix_cache_hits_total")
    grown = chat(extended + "\nReply with the single word GROWN.", 8)
    matched = chat(extended + "\nOther thread: reply with the single word MATCH.", 8)
    hits_after = metric(get("/metrics"), "vllm:prefix_cache_hits_total")
    extension = {
        "grown_ok": grown.get("ok"),
        "grown_prompt_n": grown.get("prompt_n"),
        "match_ok": matched.get("ok"),
        "match_prompt_n": matched.get("prompt_n"),
        "prefix_hits_delta": hits_after - hits_before,
    }
    print(
        f"extend prompt_n={grown.get('prompt_n')} match prompt_n={matched.get('prompt_n')} "
        f"prefix_hits_delta={extension['prefix_hits_delta']:.0f}",
        flush=True,
    )

    after = get("/metrics")
    summary = {
        "model": info["id"],
        "max_model_len": info.get("max_model_len"),
        "context_probe": {k: ctx.get(k) for k in ("ok", "prompt_n", "out_n", "finish", "wall_s", "error")},
        "unique": [
            {k: r[k] for k in ("n", "ok", "fail", "wall_s", "out_tokens", "aggregate_tok_s")}
            for r in unique_runs
        ],
        "extension": extension,
        "shared": [
            {k: r[k] for k in ("n", "ok", "fail", "wall_s", "out_tokens", "aggregate_tok_s", "prefix_hits_delta")}
            for r in shared_runs
        ],
        "prefix_hits_before": metric(before, "vllm:prefix_cache_hits_total"),
        "prefix_hits_after": metric(after, "vllm:prefix_cache_hits_total"),
        "prefix_queries_after": metric(after, "vllm:prefix_cache_queries_total"),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {OUT}", flush=True)
    return 0 if ctx.get("ok") and unique_runs and unique_runs[-1]["fail"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
