"""Fast live dashboard for MMAScout-Strix-Halo swarm tests and Radiance."""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGE = os.path.join(ROOT, "ui", "live.html")
LIVE_FILE = os.environ.get(
    "MMASCOUT_LIVE_FILE", os.path.join(ROOT, "cache", "orch-live.json")
)
RESOURCE_FILE = os.environ.get(
    "MMASCOUT_RESOURCE_FILE", os.path.join(ROOT, "cache", "orch-resources.json")
)
PORT = int(os.environ.get("MMASCOUT_PORT", "8096"))
UI_PORT = int(os.environ.get("MMASCOUT_UI_PORT", "8765"))

LOCK = threading.Lock()
CACHE = {"engine": {}, "sessions": {}, "engine_ok": False, "fetched": 0.0}


def _clamp_gpu(sample: dict) -> dict:
    gpu = sample.get("gpu_pct")
    if isinstance(gpu, (int, float)) and gpu > 100:
        sample = dict(sample)
        sample["gpu_pct"] = 100
    return sample


def read_json(path: str) -> dict:
    for _ in range(6):
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            time.sleep(0.01)
        except OSError:
            time.sleep(0.01)
    return {}


def fetch(path: str) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=0.35) as r:
        data = json.loads(r.read().decode("utf-8", "replace"))
    return data if isinstance(data, dict) else {}


def refresh_engine() -> None:
    engine: dict = {}
    sessions: dict = {}
    ok = False
    try:
        engine = fetch("/stats")
        ok = True
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        engine = {}
    if ok:
        try:
            sessions = fetch("/sessions")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            sessions = {}
    with LOCK:
        CACHE["engine"] = engine
        CACHE["sessions"] = sessions
        CACHE["engine_ok"] = ok
        CACHE["fetched"] = time.time()


def poller() -> None:
    while True:
        refresh_engine()
        time.sleep(0.15)


def snapshot() -> dict:
    with LOCK:
        engine = CACHE["engine"]
        sessions = CACHE["sessions"]
        ok = CACHE["engine_ok"]
        fetched = CACHE["fetched"]
    rows = sessions.get("sessions") or []
    named = 0
    on_device = 0
    offloaded = 0
    moving = 0
    claimed_tokens = 0
    device_blocks = 0
    host_blocks = 0
    for row in rows:
        claimed_tokens += int(row.get("tokens") or 0)
        device_blocks += int(row.get("on_device") or 0)
        host_blocks += int(row.get("on_host") or 0)
        if row.get("label"):
            named += 1
        if int(row.get("on_device") or 0) > 0:
            on_device += 1
        if int(row.get("on_host") or 0) > 0:
            offloaded += 1
        if row.get("moving"):
            moving += 1
    pool = sessions.get("pool") or {}
    unique = int(pool.get("tokens_used") or engine.get("kv_tokens_used") or 0)
    unshared = int(pool.get("unshared_tokens") or engine.get("kv_tokens_cached") or 0)
    occupancy = sessions.get("occupancy") or {}
    moved = sessions.get("moved") or {}
    requests = engine.get("requests") or []
    phase = engine.get("step_open_phase")
    phase_name = {-1: "idle", 0: "prefill", 1: "decode", 2: "mixed"}.get(phase, "unknown")
    return {
        "ts": time.time(),
        "engine_ok": ok,
        "engine_age_ms": int(max(0.0, time.time() - fetched) * 1000) if fetched else None,
        "phase": phase_name,
        "engine": engine,
        "sessions": sessions,
        "kv": {
            "cached_conversations": len(rows),
            "named_conversations": named,
            "on_device_conversations": on_device,
            "offloaded_conversations": offloaded,
            "moving_conversations": moving,
            "claimed_tokens": claimed_tokens,
            "unique_tokens": unique,
            "unshared_tokens": unshared,
            "shared_tokens": max(0, claimed_tokens - unique),
            "device_blocks_named": device_blocks,
            "host_blocks_named": host_blocks,
            "pool_bytes_used": pool.get("bytes_used") or engine.get("kv_bytes_used"),
            "pool_bytes_total": pool.get("bytes_total") or engine.get("kv_bytes_total"),
            "host_bytes": occupancy.get("host_bytes"),
            "host_cap_bytes": occupancy.get("host_cap_bytes"),
            "host_tier": bool((sessions.get("tiers") or {}).get("host")),
            "moved_to_host": moved.get("to_host"),
            "promoted": moved.get("promoted"),
            "dropped": moved.get("dropped"),
            "prefix_hit_rate": engine.get("prefix_hit_rate"),
            "linear_hit_rate": engine.get("linear_hit_rate"),
            "running_requests": len(requests),
        },
        "test": read_json(LIVE_FILE),
        "resources": _clamp_gpu(read_json(RESOURCE_FILE)),
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/live.html"):
            try:
                with open(PAGE, "rb") as f:
                    body = f.read()
            except OSError:
                self._send(500, b"live page missing", "text/plain")
                return
            self._send(200, body, "text/html; charset=utf-8")
            return
        if path == "/api/live":
            body = json.dumps(snapshot(), separators=(",", ":")).encode("utf-8")
            self._send(200, body, "application/json")
            return
        self._send(404, b"not found", "text/plain")


def main() -> None:
    threading.Thread(target=poller, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", UI_PORT), Handler)
    print(f"live UI http://127.0.0.1:{UI_PORT}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
