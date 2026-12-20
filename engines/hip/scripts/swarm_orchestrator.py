"""Visible swarm KV orchestrator for MMAScout-Strix-Halo 0.10.0."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

PORT = int(os.environ.get("MMASCOUT_PORT", "8096"))
MODEL = os.environ.get("MMASCOUT_MODEL", "mmascout-qwen4-k8v4-k7")
OUT = os.environ.get(
    "MMASCOUT_SWARM_OUT",
    r"C:\Projects\MMAScout-Strix-Halo\benches\swarm-orchestrator-v0.10.0.json",
)
MIN_PROMPT = 8192
RESOURCE_FILE = os.environ.get(
    "MMASCOUT_RESOURCE_FILE",
    r"C:\Projects\MMAScout-Strix-Halo\cache\orch-resources.json",
)
LIVE_FILE = os.environ.get(
    "MMASCOUT_LIVE_FILE",
    r"C:\Projects\MMAScout-Strix-Halo\cache\orch-live.json",
)
ROUND_TITLES = [
    "Cold charter",
    "Eight bots, same charter",
    "One changed character",
    "Short shared prompt floor",
    "Charter grows, another bot matches",
    "Same bot continues",
    "Second swarm stays separate",
    "Save, then reset",
    "Eight bots again after reset",
]
LIVE_LOCK = threading.Lock()
LIVE = {
    "version": "0.10.0",
    "status": "starting",
    "round": 0,
    "round_total": len(ROUND_TITLES),
    "round_title": "",
    "passed": 0,
    "failed": 0,
    "resources": {},
    "rounds": [{"n": i + 1, "title": title, "state": "pending", "detail": "", "peak": {}} for i, title in enumerate(ROUND_TITLES)],
    "events": [],
    "updated": 0.0,
}


def charter(tag: str) -> str:
    line = f"{tag} swarm charter stays byte-identical for every bot. "
    return f"MMAScout {tag} charter.\n" + (line * 900)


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


def chat(messages, session_id: str, max_tokens: int = 8, timeout: int = 1800):
    body = {
        "model": MODEL,
        "session_id": session_id,
        "messages": messages,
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
        return {
            "ok": False,
            "error": str(exc),
            "wall_s": round(time.perf_counter() - t0, 2),
            "session_id": session_id,
        }
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    choice = data["choices"][0]
    return {
        "ok": True,
        "session_id": session_id,
        "wall_s": round(time.perf_counter() - t0, 2),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "cache_n": int(timings.get("cache_n") or 0),
        "out_n": int(timings.get("predicted_n") or usage.get("completion_tokens") or 0),
        "finish": choice.get("finish_reason"),
        "text": ((choice.get("message") or {}).get("content") or "")[:120],
    }


def ask(prompt: str, session_id: str):
    return chat([{"role": "user", "content": prompt}], session_id)


def publish() -> None:
    with LIVE_LOCK:
        LIVE["resources"] = read_resources()
        LIVE["updated"] = time.time()
        payload = json.dumps(LIVE)
        tmp = f"{LIVE_FILE}.{os.getpid()}.{threading.get_ident()}.tmp"
        os.makedirs(os.path.dirname(LIVE_FILE), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(payload)
        for _ in range(12):
            try:
                os.replace(tmp, LIVE_FILE)
                return
            except OSError:
                time.sleep(0.02)
        # A reader can hold the live file open on Windows. Write it in place
        # rather than stopping the test run.
        try:
            with open(LIVE_FILE, "w", encoding="utf-8") as f:
                f.write(payload)
        except OSError:
            pass
        try:
            os.remove(tmp)
        except OSError:
            pass


def note(text: str) -> None:
    print(text, flush=True)
    with LIVE_LOCK:
        LIVE["events"].append(text)
        LIVE["events"] = LIVE["events"][-40:]
    publish()


def show(name: str, row: dict) -> None:
    note(
        f"  {name}: ok={row.get('ok')} prompt={row.get('prompt_tokens')} "
        f"cache={row.get('cache_n')} wall={row.get('wall_s')}s err={row.get('error')}"
    )


def read_resources() -> dict:
    try:
        with open(RESOURCE_FILE, "r", encoding="utf-8-sig") as f:
            sample = json.load(f)
        gpu = sample.get("gpu_pct")
        if isinstance(gpu, (int, float)) and gpu > 100:
            sample["gpu_pct"] = 100
        return sample
    except (OSError, json.JSONDecodeError):
        return {}


def fmt_resources(sample: dict) -> str:
    if not sample:
        return "resources unavailable"
    return (
        f"CPU {sample.get('cpu_pct')}%  "
        f"RAM {sample.get('ram_used_gib')} GiB used, {sample.get('ram_avail_gib')} GiB free  "
        f"radiance WS {sample.get('radiance_ws_gib')} GiB  "
        f"radiance CPU {sample.get('radiance_cpu_pct')}%  "
        f"GPU {sample.get('gpu_pct')}%  "
        f"GPU dedicated {sample.get('gpu_dedicated_gib')} GiB"
    )


class RoundMonitor:
    def __init__(self) -> None:
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(0.5):
            sample = read_resources()
            if sample:
                self.samples.append(sample)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        self._thread.join(timeout=2)
        peak = {}
        for key in ("cpu_pct", "ram_used_gib", "radiance_ws_gib", "radiance_cpu_pct", "gpu_pct", "gpu_dedicated_gib"):
            vals = [s.get(key) for s in self.samples if isinstance(s.get(key), (int, float))]
            peak[key] = max(vals) if vals else None
        return {"samples": len(self.samples), "peak": peak, "last": self.samples[-1] if self.samples else read_resources()}


def begin_round(number: int, total: int, title: str) -> RoundMonitor:
    note(f"ROUND {number}/{total}  {title}")
    note(f"  before  {fmt_resources(read_resources())}")
    with LIVE_LOCK:
        LIVE["status"] = "running"
        LIVE["round"] = number
        LIVE["round_title"] = title
        LIVE["rounds"][number - 1]["state"] = "running"
        LIVE["rounds"][number - 1]["detail"] = fmt_resources(read_resources())
    publish()
    monitor = RoundMonitor()
    monitor.start()
    return monitor


def end_round(monitor: RoundMonitor) -> dict:
    usage = monitor.stop()
    peak = usage["peak"]
    print(
        "  peak    "
        f"CPU {peak.get('cpu_pct')}%  "
        f"RAM {peak.get('ram_used_gib')} GiB  "
        f"radiance WS {peak.get('radiance_ws_gib')} GiB  "
        f"radiance CPU {peak.get('radiance_cpu_pct')}%  "
        f"GPU {peak.get('gpu_pct')}%  "
        f"GPU dedicated {peak.get('gpu_dedicated_gib')} GiB",
        flush=True,
    )
    print(f"  after   {fmt_resources(usage.get('last') or {})}", flush=True)
    with LIVE_LOCK:
        if LIVE["round"]:
            LIVE["rounds"][LIVE["round"] - 1]["peak"] = peak
    publish()
    return usage


def record(cases: list, name: str, expect: str, row: dict, passed: bool) -> None:
    cases.append({"name": name, "expect": expect, "pass": passed, "row": row})
    note(f"  {'PASS' if passed else 'FAIL'} {name}: {expect}")
    with LIVE_LOCK:
        if passed:
            LIVE["passed"] += 1
        else:
            LIVE["failed"] += 1
        if LIVE["round"]:
            LIVE["rounds"][LIVE["round"] - 1]["state"] = "pass" if passed else "fail"
            LIVE["rounds"][LIVE["round"] - 1]["detail"] = expect
    publish()


def heartbeat(stop: threading.Event) -> None:
    while not stop.wait(0.25):
        publish()


def parallel_bots(alpha: str, prefix: str) -> tuple[int, list]:
    jobs = [
        (alpha + f"\nBot {i}: reply with the single word BOT{i}.", f"{prefix}/bot-{i}")
        for i in range(8)
    ]
    rows = [None] * 8
    with ThreadPoolExecutor(max_workers=8) as pool:
        fut = {pool.submit(ask, prompt, sid): i for i, (prompt, sid) in enumerate(jobs)}
        for f in as_completed(fut):
            rows[fut[f]] = f.result()
    hits = 0
    for i, row in enumerate(rows):
        show(f"{prefix}-bot-{i}", row or {})
        if row and row.get("ok") and int(row.get("cache_n") or 0) > 0:
            hits += 1
    return hits, rows


def main() -> int:
    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()
    with LIVE_LOCK:
        LIVE["status"] = "starting"
        LIVE["passed"] = 0
        LIVE["failed"] = 0
    publish()

    models = json.loads(get("/v1/models"))
    info = models["data"][0]
    note(f"MODEL {info['id']} max_model_len={info.get('max_model_len')} state={info.get('state')}")
    status, reset = post("/reset_prefix_cache", {})
    note(f"RESET status={status} {json.dumps(reset)}")

    cases: list[dict] = []
    alpha = charter("ALPHA")
    beta = charter("BETA")
    total = len(ROUND_TITLES)

    mon = begin_round(1, total, ROUND_TITLES[0])
    warm = ask(alpha + "\nReply with the single word WARM.", "orch/alpha/warm")
    show("warm", warm)
    record(
        cases,
        "cold charter",
        f"prompt >= {MIN_PROMPT} and cache 0",
        warm,
        bool(warm.get("ok") and int(warm.get("prompt_tokens") or 0) >= MIN_PROMPT and int(warm.get("cache_n") or 0) == 0),
    )
    end_round(mon)

    mon = begin_round(2, total, ROUND_TITLES[1])
    hits, rows = parallel_bots(alpha, "orch/alpha")
    record(cases, "eight bots share charter", "8/8 cache hits", {"hits": hits, "rows": rows}, hits == 8)
    end_round(mon)

    mon = begin_round(3, total, ROUND_TITLES[2])
    changed = "X" + alpha[1:]
    miss = ask(changed + "\nReply with the single word MISS.", "orch/alpha/changed")
    show("changed", miss)
    record(
        cases,
        "changed charter misses",
        "cache 0",
        miss,
        bool(miss.get("ok") and int(miss.get("cache_n") or 0) == 0),
    )
    end_round(mon)

    mon = begin_round(4, total, ROUND_TITLES[3])
    short = "Short shared line for the swarm floor check. " * 20
    short_a = ask(short + "\nReply with the single word SHORTA.", "orch/short/a")
    short_b = ask(short + "\nReply with the single word SHORTB.", "orch/short/b")
    show("short-a", short_a)
    show("short-b", short_b)
    short_prompt = int(short_b.get("prompt_tokens") or 0)
    record(
        cases,
        "short prompt stays under the reuse floor",
        f"prompt < {MIN_PROMPT} and second request cache 0",
        {"a": short_a, "b": short_b},
        bool(short_b.get("ok") and short_prompt < MIN_PROMPT and int(short_b.get("cache_n") or 0) == 0),
    )
    end_round(mon)

    mon = begin_round(5, total, ROUND_TITLES[4])
    grown_text = alpha + ("Added swarm finding that later bots must match. " * 280)
    grown = ask(grown_text + "\nReply with the single word GROWN.", "orch/alpha/grown")
    matched = ask(grown_text + "\nOther bot: reply with the single word MATCH.", "orch/alpha/match")
    show("grown", grown)
    show("match", matched)
    record(
        cases,
        "grown charter is matched deeper",
        "match cache > grown cache",
        {"grown": grown, "matched": matched},
        bool(
            grown.get("ok")
            and matched.get("ok")
            and int(matched.get("cache_n") or 0) > int(grown.get("cache_n") or 0)
        ),
    )
    end_round(mon)

    mon = begin_round(6, total, ROUND_TITLES[5])
    first = ask(alpha + "\nBot 0: reply with the single word BOT0.", "orch/alpha/cont")
    follow = chat(
        [
            {"role": "user", "content": alpha + "\nBot 0: reply with the single word BOT0."},
            {"role": "assistant", "content": first.get("text") or "BOT0"},
            {"role": "user", "content": "Continue. Reply with the single word NEXT."},
        ],
        "orch/alpha/cont",
    )
    show("continue-first", first)
    show("continue-next", follow)
    record(
        cases,
        "same bot continues",
        "follow-up cache > 0",
        {"first": first, "follow": follow},
        bool(follow.get("ok") and int(follow.get("cache_n") or 0) > 0),
    )
    end_round(mon)

    mon = begin_round(7, total, ROUND_TITLES[6])
    beta_warm = ask(beta + "\nReply with the single word BETA.", "orch/beta/warm")
    beta_bot = ask(beta + "\nBot 0: reply with the single word BETA0.", "orch/beta/bot-0")
    alpha_again = ask(alpha + "\nReply with the single word ALPHA2.", "orch/alpha/again")
    show("beta-warm", beta_warm)
    show("beta-bot", beta_bot)
    show("alpha-again", alpha_again)
    record(
        cases,
        "second swarm reuses only its own charter",
        "beta bot hits, alpha still hits",
        {"beta_warm": beta_warm, "beta_bot": beta_bot, "alpha_again": alpha_again},
        bool(
            beta_bot.get("ok")
            and int(beta_bot.get("cache_n") or 0) > 0
            and alpha_again.get("ok")
            and int(alpha_again.get("cache_n") or 0) > 0
        ),
    )
    end_round(mon)

    mon = begin_round(8, total, ROUND_TITLES[7])
    save_status, saved = post("/admin/prefix-cache/save", {})
    note(f"  save status={save_status} {json.dumps(saved)}")
    reset_status, dropped = post("/reset_prefix_cache", {})
    note(f"  reset status={reset_status} {json.dumps(dropped)}")
    after = ask(alpha + "\nReply with the single word AFTER.", "orch/alpha/after-reset")
    show("after-reset", after)
    record(
        cases,
        "save then reset",
        "save 200 and charter cache 0 after reset",
        {"save": saved, "reset": dropped, "after": after},
        bool(save_status == 200 and reset_status == 200 and after.get("ok") and int(after.get("cache_n") or 0) == 0),
    )
    end_round(mon)

    mon = begin_round(9, total, ROUND_TITLES[8])
    again_hits, again_rows = parallel_bots(alpha, "orch/alpha-again")
    record(
        cases,
        "eight bots share charter after reset",
        "8/8 cache hits",
        {"hits": again_hits, "rows": again_rows},
        again_hits == 8,
    )
    end_round(mon)

    passed = sum(1 for c in cases if c["pass"])
    summary = {
        "version": "0.10.0",
        "passed": passed,
        "total": len(cases),
        "ok": passed == len(cases),
        "cases": cases,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    note(f"{passed}/{len(cases)} checks passed")
    for c in cases:
        note(f"  {'PASS' if c['pass'] else 'FAIL'} {c['name']}")
    note(f"wrote {OUT}")
    with LIVE_LOCK:
        LIVE["status"] = "done" if summary["ok"] else "failed"
        LIVE["round_title"] = f"{passed}/{len(cases)} checks passed"
    publish()
    stop.set()
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
