"""MMAScout Unified Studio — Engine-Agnostic Web UI & API (`tools/mmascout_studio.py`).

Works BOTH:
  1. Standalone on ANY machine (GTX 1080 / 2080 Ti / 3080 Ti / RTX 50-series / 4x DGX Spark / AMD Strix Halo):
       python tools/mmascout_studio.py --port 8088 --open
  2. Embedded inside RadiSalt's serve.server at /studio and /api/mmascout/*.

Lets users inspect any .gguf or .basalt model, download published presets (16-stream parallel),
and splice low-quant bases + high-quant bookends from one unified browser UI.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PRESETS_PATH = REPO_ROOT / "models" / "bookend_presets.json"
PACK_PY = REPO_ROOT / "tools" / "mmascout_pack.py"

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict] = {}
_JOB_SEQ = 0


def detect_hardware() -> dict:
    gpus = []
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                try:
                    cap = float(parts[1])
                except ValueError:
                    cap = 0.0
                gpus.append({"name": parts[0], "compute_cap": parts[1], "vram": parts[2], "blackwell": cap >= 12.0})
    except Exception:
        pass
    has_blackwell = any(g["blackwell"] for g in gpus)
    rec = (
        "Blackwell (sm_120/sm_121) detected — supports full RadiSalt CUDA (.basalt) AND GGUF bookend splicing."
        if has_blackwell
        else (
            "Non-Blackwell NVIDIA GPU detected — use GGUF (.gguf) bookend splicing + llama-server CUDA (supports Pascal 1080, Turing 2080 Ti, Ampere 3080 Ti)."
            if gpus
            else "No NVIDIA GPU detected via nvidia-smi — you can still inspect, download, or splice .gguf / .rad / .basalt packs."
        )
    )
    return {"gpus": gpus, "has_blackwell": has_blackwell, "recommendation": rec}


def load_presets() -> dict:
    return json.loads(PRESETS_PATH.read_text(encoding="utf-8"))


def run_inspect(path: str) -> dict:
    p = subprocess.run(
        [sys.executable, str(PACK_PY), "inspect", path],
        capture_output=True,
        text=True,
        timeout=60,
    )
    return {"ok": p.returncode == 0, "output": (p.stdout + p.stderr).strip()}


def start_job(title: str, cmd: list[str]) -> dict:
    global _JOB_SEQ
    with _JOBS_LOCK:
        _JOB_SEQ += 1
        jid = f"job-{_JOB_SEQ}"
        job = {
            "id": jid,
            "title": title,
            "cmd": " ".join(cmd),
            "status": "running",
            "started_at": time.strftime("%H:%M:%S"),
            "exit_code": None,
            "lines": [],
        }
        _JOBS[jid] = job

    def _worker():
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                with _JOBS_LOCK:
                    job["lines"].append(line.rstrip("\r\n"))
                    if len(job["lines"]) > 400:
                        job["lines"] = job["lines"][-400:]
            rc = proc.wait()
            with _JOBS_LOCK:
                job["exit_code"] = rc
                job["status"] = "succeeded" if rc == 0 else "failed"
        except Exception as exc:
            with _JOBS_LOCK:
                job["lines"].append(f"ERROR: {exc}")
                job["exit_code"] = -1
                job["status"] = "failed"

    threading.Thread(target=_worker, daemon=True).start()
    return job


def list_jobs() -> list[dict]:
    with _JOBS_LOCK:
        return [
            {
                "id": j["id"],
                "title": j["title"],
                "status": j["status"],
                "started_at": j["started_at"],
                "exit_code": j["exit_code"],
                "tail": "\n".join(j["lines"][-40:]),
            }
            for j in reversed(list(_JOBS.values()))
        ]


STUDIO_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>MMAScout Unified Studio — Bookend Splicer & Model Hub</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --bd:#30363d; --fg:#e6edf3; --muted:#8b949e; --acc:#2f81f7; --ok:#3fb950; --warn:#d29922; --err:#f85149; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--fg); line-height:1.45; }
  header { padding:16px 24px; border-bottom:1px solid var(--bd); display:flex; align-items:center; gap:14px; flex-wrap:wrap; background:#0b0f14; }
  header h1 { margin:0; font-size:18px; font-weight:650; }
  .pill { display:inline-block; padding:2px 9px; border-radius:999px; font-size:12px; font-weight:600; border:1px solid var(--bd); color:var(--muted); }
  .pill.ok { color:var(--ok); border-color:rgba(63,185,80,.4); background:rgba(63,185,80,.1); }
  .pill.warn { color:var(--warn); border-color:rgba(210,153,34,.4); background:rgba(210,153,34,.1); }
  .pill.acc { color:#79c0ff; border-color:rgba(47,129,247,.4); background:rgba(47,129,247,.1); }
  .wrap { max-width:1200px; margin:0 auto; padding:20px 24px 60px; }
  .banner { padding:12px 16px; border:1px solid var(--bd); border-radius:8px; background:var(--card); margin-bottom:18px; font-size:13px; }
  .tabs { display:flex; gap:8px; margin-bottom:18px; border-bottom:1px solid var(--bd); padding-bottom:10px; flex-wrap:wrap; }
  .tab { background:transparent; color:var(--muted); border:1px solid transparent; padding:7px 14px; border-radius:6px; cursor:pointer; font-size:14px; font-weight:600; }
  .tab.active { color:var(--fg); background:var(--card); border-color:var(--bd); }
  .grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(340px,1fr)); gap:14px; }
  .card { background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:16px; display:flex; flex-direction:column; gap:8px; }
  .card h3 { margin:0; font-size:15px; }
  .meta { font-size:12px; color:var(--muted); }
  .verified { font-size:12px; color:var(--ok); }
  label { display:block; font-size:12px; color:var(--muted); margin:10px 0 4px; font-weight:600; }
  input, select { width:100%; padding:8px 10px; border-radius:6px; border:1px solid var(--bd); background:#0d1117; color:var(--fg); font-size:13px; }
  .row { display:flex; gap:10px; flex-wrap:wrap; }
  .row > * { flex:1; min-width:160px; }
  button.btn { background:var(--acc); color:#fff; border:none; padding:8px 14px; border-radius:6px; font-weight:600; font-size:13px; cursor:pointer; }
  button.btn.sec { background:#21262d; border:1px solid var(--bd); color:var(--fg); }
  button.btn:hover { filter:brightness(1.1); }
  pre { background:#0b0f14; border:1px solid var(--bd); border-radius:6px; padding:12px; font-size:12px; overflow:auto; max-height:280px; white-space:pre-wrap; margin:6px 0 0; }
  .hidden { display:none; }
  a { color:#79c0ff; text-decoration:none; }
</style>
</head>
<body>
<header>
  <h1>MMAScout Unified Studio</h1>
  <span class="pill acc">Basalt (.basalt) + llama.cpp (.gguf) + Strix Halo (.rad)</span>
  <span style="flex:1"></span>
  <a href="/" style="font-size:13px;">Console Home</a>
</header>
<div class="wrap">
  <div id="hw-banner" class="banner">Detecting local GPU hardware...</div>

  <div class="tabs">
    <button class="tab active" onclick="showTab('presets', this)">1. Published Presets &amp; Downloads</button>
    <button class="tab" onclick="showTab('splice', this)">2. Convert &amp; Splice Any Model</button>
    <button class="tab" onclick="showTab('jobs', this)">3. Live Jobs &amp; Logs (<span id="job-count">0</span>)</button>
  </div>

  <!-- TAB 1: PRESETS -->
  <section id="tab-presets">
    <div class="row" style="margin-bottom:14px; align-items:flex-end;">
      <div>
        <label>Default Output Folder</label>
        <input id="preset-out-dir" value="E:\Models\mmascout" />
      </div>
      <div style="flex:0 0 220px;">
        <label>Filter Engine Format</label>
        <select id="preset-filter" onchange="renderPresets()">
          <option value="all">All Formats (.basalt + .gguf)</option>
          <option value="basalt">Basalt CUDA (.basalt — Blackwell / DGX Spark)</option>
          <option value="gguf">GGUF (.gguf — 1080 / 2080 Ti / 3080 Ti / Any GPU)</option>
        </select>
      </div>
    </div>
    <div id="preset-grid" class="grid"></div>
  </section>

  <!-- TAB 2: CUSTOM SPLICER -->
  <section id="tab-splice" class="hidden">
    <div class="card" style="margin-bottom:16px;">
      <h3>Inspect Any Model (.gguf local/URL or .basalt local)</h3>
      <div class="row" style="align-items:flex-end;">
        <div>
          <label>Model Path or Hugging Face Resolve URL</label>
          <input id="inspect-path" placeholder="e.g. E:\Models\gguf\model-IQ1_S.gguf or https://huggingface.co/.../resolve/main/model.gguf" />
        </div>
        <div style="flex:0 0 140px;">
          <button class="btn sec" style="width:100%;" onclick="doInspect()">Inspect Layers</button>
        </div>
      </div>
      <pre id="inspect-out" class="hidden"></pre>
    </div>

    <div class="card">
      <h3>Splice Low-Quant Base + High-Quant Bookends</h3>
      <div class="row">
        <div>
          <label>Target Format</label>
          <select id="sp-fmt" onchange="toggleFmt()">
            <option value="gguf">GGUF (.gguf — works on 1080 / 2080 Ti / 3080 Ti / 50-series / llama.cpp)</option>
            <option value="basalt">Basalt (.basalt — RadiSalt CUDA Blackwell / DGX Spark)</option>
          </select>
        </div>
        <div>
          <label>Bookend Layers Per End (1L / 2L / 3L / 4L)</label>
          <input id="sp-bookends" type="number" value="2" min="1" max="8" />
        </div>
        <div>
          <label>Optional Explicit Layers (overrides per-end)</label>
          <input id="sp-layers" placeholder="e.g. 0,1,38,39 or 3,4,36,37" />
        </div>
      </div>

      <label>Low-Quant Base Model (local path or HF resolve URL for GGUF)</label>
      <input id="sp-base" placeholder="e.g. E:\Models\gguf\Model-IQ1_S.gguf" />

      <label id="sp-donor-lbl">High-Quant Donor GGUF(s) (local path or comma-separated HF URLs — Range-fetches ONLY bookend layers!)</label>
      <input id="sp-donor" placeholder="e.g. https://huggingface.co/.../Model-MXFP4-00001-of-00002.gguf, https://huggingface.co/.../00002-of-00002.gguf" />

      <div class="row" id="sp-gguf-opts">
        <div>
          <label>Tensor Scope</label>
          <select id="sp-scope">
            <option value="auto">auto (MoE experts for MoE, FFN for Dense)</option>
            <option value="moe">moe (routed expert tensors only)</option>
            <option value="ffn">ffn (all FFN weights in bookend layers)</option>
            <option value="attn">attn (attention projections in bookend layers)</option>
            <option value="all">all (every weight tensor in bookend layers)</option>
          </select>
        </div>
        <div style="display:flex; align-items:flex-end; padding-bottom:6px;">
          <label style="display:flex; align-items:center; gap:8px; margin:0; cursor:pointer;">
            <input id="sp-embed" type="checkbox" style="width:auto;" /> Also upgrade token_embd &amp; output.weight from donor
          </label>
        </div>
      </div>

      <label>Output File Path</label>
      <input id="sp-out" placeholder="e.g. E:\Models\gguf\Model-IQ1_S-2L-Bookends.gguf" />

      <div style="margin-top:12px;">
        <button class="btn" onclick="startSplice()">Start Bookend Splice Job</button>
      </div>
    </div>
  </section>

  <!-- TAB 3: JOBS -->
  <section id="tab-jobs" class="hidden">
    <div id="jobs-list" style="display:flex; flex-direction:column; gap:12px;"></div>
  </section>
</div>

<script>
let PRESETS = [];

function showTab(id, btn) {
  document.querySelectorAll('section[id^="tab-"]').forEach(s => s.classList.add('hidden'));
  document.getElementById('tab-' + id).classList.remove('hidden');
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  if (btn) btn.classList.add('active');
}

function toggleFmt() {
  const fmt = document.getElementById('sp-fmt').value;
  document.getElementById('sp-gguf-opts').classList.toggle('hidden', fmt !== 'gguf');
  document.getElementById('sp-donor-lbl').textContent = fmt === 'gguf'
    ? 'High-Quant Donor GGUF(s) (local path or comma-separated HF URLs — Range-fetches ONLY bookend layers!)'
    : 'BF16 Safetensors Checkpoint Directory (for MXFP8 bookend quantization)';
}

async function init() {
  const [hw, pr] = await Promise.all([
    fetch('/api/mmascout/hardware').then(r => r.json()),
    fetch('/api/mmascout/presets').then(r => r.json()),
  ]);
  PRESETS = pr.presets || [];
  const gpus = (hw.gpus || []).map(g => `${g.name} (sm_${g.compute_cap.replace('.','')}, ${g.vram})`).join(' · ') || 'None detected';
  document.getElementById('hw-banner').innerHTML =
    `<b>Detected Hardware:</b> ${gpus}<br><span style="color:${hw.has_blackwell ? '#3fb950' : '#d29922'}">${hw.recommendation}</span>`;
  renderPresets();
  pollJobs();
  setInterval(pollJobs, 2500);
}

function renderPresets() {
  const filt = document.getElementById('preset-filter').value;
  const grid = document.getElementById('preset-grid');
  const items = PRESETS.filter(p => filt === 'all' || p.format === filt);
  grid.innerHTML = items.map(p => `
    <div class="card">
      <div class="row" style="justify-content:space-between; align-items:center;">
        <span class="pill ${p.format === 'basalt' ? 'acc' : 'ok'}">${p.format.toUpperCase()}</span>
        <span class="meta">~${p.est_size_gib} GiB · ${p.base_quant} + ${p.bookends_per_end}L ${p.bookend_quant}</span>
      </div>
      <h3>${p.name}</h3>
      <div class="meta">Preset ID: <code>${p.id}</code> · Layers: ${p.layers.length ? p.layers.join(',') : 'full'}</div>
      <div class="verified">${p.verified}</div>
      <div style="margin-top:auto; padding-top:8px;">
        <button class="btn" onclick="buildPreset('${p.id}', '${p.format}')">${p.prebuilt_hf ? 'Download Published Pack' : 'Build / Splice Preset'}</button>
      </div>
    </div>
  `).join('');
}

async function doInspect() {
  const path = document.getElementById('inspect-path').value.trim();
  if (!path) return;
  const pre = document.getElementById('inspect-out');
  pre.classList.remove('hidden');
  pre.textContent = 'Inspecting header...';
  const r = await fetch('/api/mmascout/inspect', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ path })
  }).then(x => x.json());
  pre.textContent = r.output || 'No output';
}

async function buildPreset(id, fmt) {
  const dir = document.getElementById('preset-out-dir').value.trim().replace(/[\\/]+$/, '');
  const out = `${dir}\\${id}.${fmt}`;
  await fetch('/api/mmascout/build', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ preset: id, out })
  });
  showTab('jobs', document.querySelectorAll('.tab')[2]);
  pollJobs();
}

async function startSplice() {
  const fmt = document.getElementById('sp-fmt').value;
  const payload = {
    format: fmt,
    base: document.getElementById('sp-base').value.trim(),
    donor: document.getElementById('sp-donor').value.trim(),
    out: document.getElementById('sp-out').value.trim(),
    bookends: parseInt(document.getElementById('sp-bookends').value || '2', 10),
    layers: document.getElementById('sp-layers').value.trim() || null,
    scope: document.getElementById('sp-scope').value,
    upgrade_embed: document.getElementById('sp-embed').checked,
  };
  if (!payload.base || !payload.donor || !payload.out) {
    alert('Please fill Base, Donor, and Output File Path.');
    return;
  }
  await fetch('/api/mmascout/splice', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify(payload)
  });
  showTab('jobs', document.querySelectorAll('.tab')[2]);
  pollJobs();
}

async function pollJobs() {
  const jobs = await fetch('/api/mmascout/jobs').then(r => r.json());
  document.getElementById('job-count').textContent = jobs.length;
  const el = document.getElementById('jobs-list');
  if (!jobs.length) {
    el.innerHTML = '<div class="meta">No build or splice jobs started yet.</div>';
    return;
  }
  el.innerHTML = jobs.map(j => `
    <div class="card">
      <div class="row" style="justify-content:space-between; align-items:center;">
        <b>${j.title}</b>
        <span class="pill ${j.status === 'succeeded' ? 'ok' : (j.status === 'failed' ? 'warn' : 'acc')}">${j.status.toUpperCase()} (${j.started_at})</span>
      </div>
      <pre>${(j.tail || 'Starting...').replace(/</g,'&lt;')}</pre>
    </div>
  `).join('');
}

init();
</script>
</body>
</html>
"""


def handle_api_request(method: str, path: str, body_bytes: bytes = b"") -> tuple[int, str, bytes] | None:
    """Shared handler used both by standalone mmascout_studio.py and embedded RadiSalt serve.server."""
    if method == "GET" and path in ("/studio", "/studio/"):
        return 200, "text/html; charset=utf-8", STUDIO_HTML.encode("utf-8")
    if method == "GET" and path == "/api/mmascout/hardware":
        return 200, "application/json", json.dumps(detect_hardware()).encode("utf-8")
    if method == "GET" and path == "/api/mmascout/presets":
        return 200, "application/json", json.dumps(load_presets()).encode("utf-8")
    if method == "GET" and path == "/api/mmascout/jobs":
        return 200, "application/json", json.dumps(list_jobs()).encode("utf-8")

    if method == "POST" and path.startswith("/api/mmascout/"):
        payload = json.loads(body_bytes.decode("utf-8") or "{}")
        if path == "/api/mmascout/inspect":
            res = run_inspect(payload.get("path", ""))
            return 200, "application/json", json.dumps(res).encode("utf-8")
        if path == "/api/mmascout/build":
            cmd = [sys.executable, str(PACK_PY), "build", "--preset", payload["preset"], "--out", payload["out"]]
            job = start_job(f"Preset: {payload['preset']} -> {payload['out']}", cmd)
            return 200, "application/json", json.dumps({"id": job["id"], "status": job["status"]}).encode("utf-8")
        if path == "/api/mmascout/splice":
            fmt = payload.get("format", "gguf")
            if fmt == "gguf":
                cmd = [
                    sys.executable, str(PACK_PY), "splice-gguf",
                    "--base", payload["base"],
                    "--donor", payload["donor"],
                    "--out", payload["out"],
                    "--bookends", str(payload.get("bookends", 2)),
                    "--scope", payload.get("scope", "auto"),
                ]
                if payload.get("layers"):
                    cmd += ["--layers", payload["layers"]]
                if payload.get("upgrade_embed"):
                    cmd.append("--upgrade-embed")
            else:
                cmd = [
                    sys.executable, str(PACK_PY), "splice-basalt",
                    "--base", payload["base"],
                    "--checkpoint", payload["donor"],
                    "--out", payload["out"],
                    "--bookends", str(payload.get("bookends", 2)),
                    "--force",
                ]
                if payload.get("layers"):
                    cmd += ["--layers", payload["layers"]]
            job = start_job(f"Splice ({fmt}): {Path(payload['out']).name}", cmd)
            return 200, "application/json", json.dumps({"id": job["id"], "status": job["status"]}).encode("utf-8")
    return None


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, ctype: str, data: bytes):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        if path == "/":
            path = "/studio"
        res = handle_api_request("GET", path)
        if res is None:
            self._send(404, "text/plain", b"Not found")
        else:
            self._send(*res)

    def do_POST(self):
        path = urllib.parse.urlsplit(self.path).path
        n = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(n) if n > 0 else b""
        res = handle_api_request("POST", path, body)
        if res is None:
            self._send(404, "text/plain", b"Not found")
        else:
            self._send(*res)


def main():
    ap = argparse.ArgumentParser(description="MMAScout Unified Studio Web UI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--open", action="store_true", help="Open browser automatically")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    url = f"http://{args.host}:{args.port}/studio"
    print(f"MMAScout Unified Studio listening on {url}", flush=True)
    if args.open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
