"""Swarm KV probe for MMAScout-Strix-Halo 0.8.0.

Shared prefix cache, additive reuse, swarm garbage collection, and a saved
prefix cache that a later server start can load.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

PORT = int(os.environ.get("MMASCOUT_PORT", "8096"))
MODEL = os.environ.get("MMASCOUT_MODEL", "mmascout-qwen4-k8v4-k7")
ROOT = r"C:\Projects\MMAScout-Strix-Halo"
CHARTER_PATH = os.path.join(ROOT, "cache", "swarm-charter.txt")
SAVE_PATH = os.path.join(ROOT, "cache", "swarm-prefix.kv")
ARCHIVE_DIR = os.path.join(ROOT, "cache", "swarms")
OUT = os.environ.get(
    "MMASCOUT_SWARM_OUT",
    os.path.join(ROOT, "benches", "swarm-kv-mmascout-qwen4-k8v4-k7.json"),
)
SWARM = os.environ.get("MMASCOUT_SWARM_ID", "swarm-080")
# Drafter window is 2048 and checkpoints are every 2048. A hit also stops 2048
# tokens before the prompt end, so every bot prompt must clear 8192 tokens and
# the identical charter must cover the checkpoint that hit resumes from.
MIN_PROMPT = 8192


def charter_text() -> str:
    line = "Swarm charter stays byte-identical for every bot in this swarm. "
    return "MMAScout swarm charter.\n" + (line * 900)


def extension_text(charter: str) -> str:
    # The drafter refill stops a hit 2048 tokens before the prompt end, so the
    # extension has to push the next 2048-token checkpoint under that cap.
    return charter + ("Added swarm finding that later bots must match. " * 280)


def get(path: str, timeout: int = 30) -> str:
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def post(path: str, body: dict | None = None, timeout: int = 600):
    data = b"" if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
            return r.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"error": raw}
        return exc.code, parsed


def delete(path: str, timeout: int = 30):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", method="DELETE")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
            return r.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"error": raw}
        return exc.code, parsed


def chat(prompt: str, session_id: str, max_tokens: int = 8, timeout: int = 1800):
    body = {
        "model": MODEL,
        "session_id": session_id,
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
        return {"ok": False, "error": str(exc), "wall_s": round(time.perf_counter() - t0, 2), "session_id": session_id}
    wall = time.perf_counter() - t0
    choice = data["choices"][0]
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    return {
        "ok": True,
        "session_id": session_id,
        "wall_s": round(wall, 2),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "cache_n": int(timings.get("cache_n") or 0),
        "out_n": int(timings.get("predicted_n") or usage.get("completion_tokens") or 0),
        "finish": choice.get("finish_reason"),
        "text": ((choice.get("message") or {}).get("content") or "")[:80],
    }


def sessions():
    return json.loads(get("/sessions")).get("sessions") or []


def swarm_sessions():
    return [s for s in sessions() if str(s.get("label") or "").startswith(SWARM + "/")]


def release_swarm(keep_tokens: int):
    rows = []
    for s in swarm_sessions():
        label = s.get("label") or ""
        q = urllib.parse.urlencode({"label": label, "keep_tokens": str(keep_tokens)})
        status, body = delete("/sessions?" + q)
        rows.append({"label": label, "status": status, "body": body})
        print(f"  release {label} keep={keep_tokens} status={status} {json.dumps(body)}", flush=True)
    return rows


def write_charter(text: str) -> None:
    os.makedirs(os.path.dirname(CHARTER_PATH), exist_ok=True)
    with open(CHARTER_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def read_charter() -> str:
    with open(CHARTER_PATH, "r", encoding="utf-8") as f:
        return f.read()


def phase_live() -> dict:
    charter = charter_text()
    write_charter(charter)
    extended = extension_text(charter)
    print("=== CHARTER WARMUP ===", flush=True)
    warm = chat(charter + "\nReply with the single word WARM.", f"{SWARM}/warm")
    print(
        f"warm ok={warm.get('ok')} prompt={warm.get('prompt_tokens')} cache={warm.get('cache_n')} "
        f"wall={warm.get('wall_s')}s",
        flush=True,
    )
    if not warm.get("ok") or int(warm.get("prompt_tokens") or 0) < MIN_PROMPT:
        raise SystemExit(f"charter prompt is {warm.get('prompt_tokens')} tokens; need at least {MIN_PROMPT}")

    print("\n=== PARALLEL BOTS, SAME CHARTER ===", flush=True)
    prompts = [
        (charter + f"\nBot {i}: reply with the single word BOT{i}.", f"{SWARM}/bot-{i}")
        for i in range(4)
    ]
    rows = [None] * len(prompts)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        fut = {pool.submit(chat, p, sid): i for i, (p, sid) in enumerate(prompts)}
        for f in as_completed(fut):
            rows[fut[f]] = f.result()
    wall = round(time.perf_counter() - t0, 2)
    hits = [r for r in rows if r and r.get("ok") and int(r.get("cache_n") or 0) > 0]
    for r in rows:
        print(
            f"  {r.get('session_id')} ok={r.get('ok')} prompt={r.get('prompt_tokens')} "
            f"cache={r.get('cache_n')} wall={r.get('wall_s')}s err={r.get('error')}",
            flush=True,
        )
    print(f"parallel wall={wall}s hits={len(hits)}/{len(rows)}", flush=True)

    print("\n=== CHARTER ADDED TO, THEN MATCHED ===", flush=True)
    grown = chat(extended + "\nReply with the single word GROWN.", f"{SWARM}/grown")
    matched = chat(extended + "\nOther bot: reply with the single word MATCH.", f"{SWARM}/match")
    print(
        f"grown prompt={grown.get('prompt_tokens')} cache={grown.get('cache_n')} wall={grown.get('wall_s')}s",
        flush=True,
    )
    print(
        f"match prompt={matched.get('prompt_tokens')} cache={matched.get('cache_n')} wall={matched.get('wall_s')}s",
        flush=True,
    )

    print("\n=== SAVE SWARM KV ===", flush=True)
    status, saved = post("/admin/prefix-cache/save", {})
    print(f"save status={status} {json.dumps(saved)}", flush=True)
    archive = None
    if status == 200 and os.path.isfile(SAVE_PATH):
        os.makedirs(ARCHIVE_DIR, exist_ok=True)
        archive = os.path.join(ARCHIVE_DIR, f"{SWARM}.kv")
        shutil.copy2(SAVE_PATH, archive)
        print(f"archived {archive} bytes={os.path.getsize(archive)}", flush=True)

    keep = max(0, int(warm.get("prompt_tokens") or 0) - 64)
    print(f"\n=== SWARM GC, KEEP SHARED CHARTER ({keep} tokens) ===", flush=True)
    kept = release_swarm(keep)
    after_keep = chat(charter + "\nReply with the single word KEEP.", f"{SWARM}/after-keep")
    print(
        f"after keep prompt={after_keep.get('prompt_tokens')} cache={after_keep.get('cache_n')} "
        f"wall={after_keep.get('wall_s')}s",
        flush=True,
    )

    print("\n=== SWARM GC, DROP THIS SWARM ===", flush=True)
    dropped = release_swarm(0)
    reset_status, reset_body = post("/reset_prefix_cache", {})
    print(f"reset status={reset_status} {json.dumps(reset_body)}", flush=True)
    after_drop = chat(charter + "\nReply with the single word DROP.", f"{SWARM}/after-drop")
    print(
        f"after drop prompt={after_drop.get('prompt_tokens')} cache={after_drop.get('cache_n')} "
        f"wall={after_drop.get('wall_s')}s",
        flush=True,
    )

    shared_ok = len(hits) >= 3 and all(r.get("ok") for r in rows)
    extend_ok = bool(grown.get("ok") and matched.get("ok") and int(matched.get("cache_n") or 0) > int(grown.get("cache_n") or 0))
    save_ok = status == 200 and archive is not None and os.path.getsize(archive) > 0
    keep_ok = bool(after_keep.get("ok") and int(after_keep.get("cache_n") or 0) > 0)
    drop_ok = bool(after_drop.get("ok") and int(after_drop.get("cache_n") or 0) == 0)
    summary = {
        "phase": "live",
        "swarm": SWARM,
        "warm": warm,
        "parallel": rows,
        "parallel_hits": len(hits),
        "grown": grown,
        "matched": matched,
        "save_status": status,
        "save": saved,
        "archive": archive,
        "keep_tokens": keep,
        "released_keep": kept,
        "after_keep": after_keep,
        "released_drop": dropped,
        "reset_status": reset_status,
        "reset": reset_body,
        "after_drop": after_drop,
        "pass": {
            "shared_prefix": shared_ok,
            "extended_prefix": extend_ok,
            "saved": save_ok,
            "gc_kept_charter": keep_ok,
            "gc_dropped_swarm": drop_ok,
        },
    }
    summary["ok"] = all(summary["pass"].values())
    return summary


def phase_restore() -> dict:
    charter = read_charter()
    print("=== RESTORE PROBE ===", flush=True)
    row = chat(charter + "\nReply with the single word RESTORE.", f"{SWARM}/restore")
    print(
        f"restore prompt={row.get('prompt_tokens')} cache={row.get('cache_n')} wall={row.get('wall_s')}s "
        f"ok={row.get('ok')} err={row.get('error')}",
        flush=True,
    )
    summary = {
        "phase": "restore",
        "swarm": SWARM,
        "restore": row,
        "ok": bool(row.get("ok") and int(row.get("cache_n") or 0) > 0),
    }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("live", "restore"), default="live")
    args = ap.parse_args()
    models = json.loads(get("/v1/models"))
    info = models["data"][0]
    print(
        f"MODEL {info['id']} max_model_len={info.get('max_model_len')} state={info.get('state')} phase={args.phase}",
        flush=True,
    )
    summary = phase_live() if args.phase == "live" else phase_restore()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    prev = {}
    if os.path.isfile(OUT):
        try:
            with open(OUT, "r", encoding="utf-8") as f:
                prev = json.load(f)
        except json.JSONDecodeError:
            prev = {}
    prev[args.phase] = summary
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(prev, f, indent=2)
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {OUT}", flush=True)
    return 0 if summary.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
