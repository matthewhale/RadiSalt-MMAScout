// Copyright (c) 2026 FlopSter Studios (MIT License)
// RadiSalt-MMAScout Unified Control Panel frontend

const state = {
  hardware: null,
  config: null,
  models: [],
  engine: null,
  downloads: [],
  conversions: [],
  discovered: [],
  filter: "all",
  search: "",
  loadTarget: null,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function toast(msg, ms = 3600) {
  const el = $("#toast");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => { el.hidden = true; }, ms);
}

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// ---------------------------------------------------------------------------
// Tabs
// ---------------------------------------------------------------------------

function switchTab(name) {
  $$(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
  if (name === "convert" && state.discovered.length === 0) scanCheckpoints();
}

$$(".tab").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));

// ---------------------------------------------------------------------------
// Rendering: Hardware & Active Engine
// ---------------------------------------------------------------------------

function renderHeader() {
  const hw = state.hardware;
  if (!hw) return;

  const gpuDesc = hw.nvidia_gpus?.length
    ? hw.nvidia_gpus.map((g) => `${g.name} (${g.vram_total_gib} GB, sm_${g.compute_cap.replace(".", "")})`).join(" + ")
    : hw.amd_gpus?.length
      ? hw.amd_gpus.map((g) => g.name).join(" + ")
      : "CPU AVX Fallback";

  $("#hw-summary").textContent = `${hw.host} · ${gpuDesc} · Primary: ${hw.primary_backend.toUpperCase()}`;

  const pills = [];
  if (hw.nvidia_gpus?.length) {
    const g = hw.nvidia_gpus[0];
    pills.push(`<span class="pill">VRAM <strong>${g.vram_free_gib}/${g.vram_total_gib} GiB free</strong></span>`);
  }
  pills.push(`<span class="pill">RAM <strong>${hw.ram_free_gib}/${hw.ram_total_gib} GiB free</strong></span>`);
  pills.push(`<span class="pill">Disk <strong>${hw.disk_free_gib} GiB free</strong></span>`);
  const hf = hw.hf || {};
  pills.push(
    hf.logged_in
      ? `<span class="pill">HF <strong>${esc(hf.user)}</strong> (${esc(hf.role || "auth")})</span>`
      : `<span class="pill">HF <strong>Not signed in</strong></span>`
  );
  $("#status-pills").innerHTML = pills.join("");
  $("#hf-dest-label").textContent = `Target folder: ${hw.download_dir}`;

  const hfStatus = $("#hf-auth-status");
  if (hf.logged_in) {
    hfStatus.innerHTML = `Signed in as <strong>${esc(hf.user)}</strong> · Orgs: <code>${esc((hf.orgs || []).join(", ") || "none")}</code> · Role: <code>${esc(hf.role || "unknown")}</code>`;
  } else {
    hfStatus.textContent = "Not signed in. Public repos work without a token; add a Hugging Face token for private FlopSterStudios packs.";
  }
}

function renderEngine() {
  const e = state.engine;
  const el = $("#active-engine");
  if (e && e.running) {
    el.innerHTML = `<span class="dot dot-live"></span><span><strong>${esc(e.model_name || e.model_id)}</strong> (${esc(e.backend.toUpperCase())} :${e.port})</span>`;
    $("#engine-meta").innerHTML = `Running <code>${esc(e.model_path)}</code> on port <strong>${e.port}</strong><br/><code>${esc(e.command)}</code>`;
    $("#btn-stop-engine").disabled = false;
  } else {
    el.innerHTML = `<span class="dot dot-idle"></span><span>No model loaded</span>`;
    $("#engine-meta").textContent = e && e.exit_code !== null
      ? `Stopped (last exit code: ${e.exit_code}). Select any installed model to load.`
      : "No model running. Select any installed model in the Models tab to load.";
    $("#btn-stop-engine").disabled = true;
  }
}

// ---------------------------------------------------------------------------
// Rendering: Models Library
// ---------------------------------------------------------------------------

function renderModels() {
  const grid = $("#models-grid");
  const q = state.search.trim().toLowerCase();
  const activePath = (state.engine?.running && state.engine.model_path || "").toLowerCase();

  const filtered = state.models.filter((m) => {
    if (state.filter === "installed" && !m.installed) return false;
    if (state.filter === "downloadable" && (!m.hf_repo || m.installed)) return false;
    if (state.filter === "cuda" && m.backend !== "cuda") return false;
    if (state.filter === "hip" && m.backend !== "hip") return false;
    if (q && !(m.name.toLowerCase().includes(q) || m.precision.toLowerCase().includes(q) || m.id.toLowerCase().includes(q))) {
      return false;
    }
    return true;
  });

  if (!filtered.length) {
    grid.innerHTML = `<div class="card"><p class="muted">No models match this filter. Try scanning disk in <strong>Setup &amp; Convert</strong> or downloading from <strong>Hugging Face</strong>.</p></div>`;
    return;
  }

  grid.innerHTML = filtered.map((m) => {
    const isLoaded = m.installed && activePath && m.local_path.toLowerCase() === activePath;
    const fitClass = m.fit?.status === "fit" ? "tag-fit" : m.fit?.status === "tight" ? "tag-tight" : "tag-incompatible";
    const backClass = m.backend === "cuda" ? "tag-cuda" : m.backend === "hip" ? "tag-hip" : "tag-scout";

    const actions = [];
    if (m.installed && (m.backend === "cuda" || m.backend === "hip")) {
      actions.push(
        isLoaded
          ? `<button class="btn btn-danger" data-action="stop">Unload / Stop</button>`
          : `<button class="btn btn-primary" data-action="load" data-id="${esc(m.id)}">Load Model</button>`
      );
    }
    if (!m.installed && m.hf_repo && m.hf_files?.length) {
      actions.push(`<button class="btn btn-primary" data-action="download" data-id="${esc(m.id)}">Download from HF (${m.size_gib} GiB)</button>`);
    }
    if (m.installed) {
      actions.push(`<button class="btn btn-ghost" data-action="delete" data-path="${esc(m.local_path)}" ${isLoaded ? "disabled" : ""}>Delete</button>`);
    }

    return `
      <article class="card model-card ${isLoaded ? "loaded" : ""}">
        <div class="row between">
          <strong>${esc(m.name)}</strong>
          <span class="tag">${m.size_gib} GiB</span>
        </div>
        <div class="tags">
          <span class="tag ${backClass}">${esc(m.backend.toUpperCase())} · ${esc(m.format.toUpperCase())}</span>
          <span class="tag ${fitClass}">${esc(m.fit?.label || "")}</span>
          ${m.installed ? `<span class="tag tag-fit">Installed</span>` : `<span class="tag">Not on disk</span>`}
          ${isLoaded ? `<span class="tag tag-fit">ACTIVE</span>` : ""}
        </div>
        <p class="muted">${esc(m.precision)}</p>
        ${m.verified_scores ? `<p class="muted"><strong>Verified:</strong> ${esc(m.verified_scores)}</p>` : ""}
        ${m.installed ? `<p class="muted"><code>${esc(m.local_path)}</code></p>` : m.hf_repo ? `<p class="muted">HF: <code>${esc(m.hf_repo)}</code></p>` : ""}
        <div class="row mt">${actions.join("")}</div>
      </article>
    `;
  }).join("");
}

$("#models-grid").addEventListener("click", async (ev) => {
  const btn = ev.target.closest("button[data-action]");
  if (!btn) return;
  const action = btn.dataset.action;

  if (action === "stop") {
    try {
      state.engine = await api("/api/engine/stop", { method: "POST" });
      renderEngine();
      renderModels();
      toast("Engine stopped.");
    } catch (e) { toast(`Stop failed: ${e.message}`); }
    return;
  }

  if (action === "load") {
    const m = state.models.find((x) => x.id === btn.dataset.id);
    if (m) openLoadModal(m);
    return;
  }

  if (action === "download") {
    const m = state.models.find((x) => x.id === btn.dataset.id);
    if (!m) return;
    try {
      await api("/api/downloads", {
        method: "POST",
        body: JSON.stringify({ repo_id: m.hf_repo, files: m.hf_files, pack_id: m.id }),
      });
      toast(`Started downloading ${m.name} from ${m.hf_repo}`);
      switchTab("hf");
      pollJobs();
    } catch (e) { toast(`Download error: ${e.message}`); }
    return;
  }

  if (action === "delete") {
    const path = btn.dataset.path;
    if (!confirm(`Permanently delete ${path}?`)) return;
    try {
      await api("/api/models/delete", { method: "POST", body: JSON.stringify({ path }) });
      toast("Model deleted from disk.");
      refreshAll();
    } catch (e) { toast(`Delete failed: ${e.message}`); }
  }
});

// ---------------------------------------------------------------------------
// Load Model Modal (Hardware-tuned presets)
// ---------------------------------------------------------------------------

function openLoadModal(m) {
  state.loadTarget = m;
  $("#load-modal-title").textContent = `Load ${m.name}`;
  $("#load-modal-sub").textContent = `${m.local_path} (${m.backend.toUpperCase()})`;

  const isCuda = m.backend === "cuda";
  $("#load-cuda-fields").hidden = !isCuda;
  $("#load-hip-fields").hidden = isCuda;

  const rec = m.recommended_flags || {};
  $("#opt-port").value = state.config?.engine_port || 8080;

  if (isCuda) {
    $("#opt-cuda-kv").value = rec.kv || state.config?.cuda_defaults?.kv || "nvfp4";
    $("#opt-cuda-ctx").value = rec.max_context || state.config?.cuda_defaults?.max_context || 262144;
    $("#opt-cuda-reserve").value = rec.vram_reserve_mib ?? state.config?.cuda_defaults?.vram_reserve_mib ?? 1536;
    $("#opt-cuda-ple").value = rec.ple_io || "direct";
    $("#opt-cuda-vision").value = "off";
    $("#load-presets").innerHTML = `
      <button class="chip" data-preset="desktop16">Desktop-Friendly 16 GB (2 GiB reserve, NVFP4 KV, DirectIO)</button>
      <button class="chip" data-preset="maxspeed">Max Throughput (768 MiB reserve, RAM PLE)</button>
      <button class="chip" data-preset="quality">High-Precision KV (INT8 KV, 131k ctx)</button>
    `;
  } else {
    $("#opt-hip-kv").value = rec.kv || "k8v4";
    $("#opt-hip-ctx").value = rec.max_context || 262144;
    $("#opt-hip-scoutk").value = rec.scout_k ?? 7;
    $("#opt-hip-vramcap").value = rec.vram_cap || "";
    $("#load-presets").innerHTML = `
      <button class="chip" data-preset="halo-swarm">Strix Halo Swarm (k8v4, 262k, scout-k 7)</button>
      <button class="chip" data-preset="halo-desktop">Desktop Headroom (64 GiB VRAM cap, k8v4)</button>
    `;
  }

  $("#load-modal").hidden = false;
}

$("#load-presets").addEventListener("click", (ev) => {
  const b = ev.target.closest("button[data-preset]");
  if (!b) return;
  const p = b.dataset.preset;
  if (p === "desktop16") {
    $("#opt-cuda-kv").value = "nvfp4";
    $("#opt-cuda-ctx").value = 262144;
    $("#opt-cuda-reserve").value = 2048;
    $("#opt-cuda-ple").value = "direct";
  } else if (p === "maxspeed") {
    $("#opt-cuda-kv").value = "nvfp4";
    $("#opt-cuda-ctx").value = 262144;
    $("#opt-cuda-reserve").value = 768;
    $("#opt-cuda-ple").value = "ram";
  } else if (p === "quality") {
    $("#opt-cuda-kv").value = "int8";
    $("#opt-cuda-ctx").value = 131072;
    $("#opt-cuda-reserve").value = 1536;
    $("#opt-cuda-ple").value = "direct";
  } else if (p === "halo-swarm") {
    $("#opt-hip-kv").value = "k8v4";
    $("#opt-hip-ctx").value = 262144;
    $("#opt-hip-scoutk").value = 7;
    $("#opt-hip-vramcap").value = "";
  } else if (p === "halo-desktop") {
    $("#opt-hip-kv").value = "k8v4";
    $("#opt-hip-ctx").value = 131072;
    $("#opt-hip-scoutk").value = 7;
    $("#opt-hip-vramcap").value = "65536";
  }
});

const closeLoad = () => { $("#load-modal").hidden = true; state.loadTarget = null; };
$("#btn-close-load").addEventListener("click", closeLoad);
$("#btn-cancel-load").addEventListener("click", closeLoad);

$("#btn-confirm-load").addEventListener("click", async () => {
  const m = state.loadTarget;
  if (!m) return;
  const isCuda = m.backend === "cuda";
  const options = isCuda
    ? {
        port: Number($("#opt-port").value || 8080),
        kv: $("#opt-cuda-kv").value,
        max_context: Number($("#opt-cuda-ctx").value || 262144),
        vram_reserve_mib: Number($("#opt-cuda-reserve").value || 1536),
        ple_io: $("#opt-cuda-ple").value,
        vision: $("#opt-cuda-vision").value,
      }
    : {
        port: Number($("#opt-port").value || 8080),
        kv: $("#opt-hip-kv").value,
        max_context: Number($("#opt-hip-ctx").value || 262144),
        scout_k: Number($("#opt-hip-scoutk").value || 7),
        vram_cap: $("#opt-hip-vramcap").value.trim(),
      };
  try {
    state.engine = await api("/api/engine/load", {
      method: "POST",
      body: JSON.stringify({
        model_id: m.id,
        model_name: m.name,
        model_path: m.local_path,
        backend: m.backend,
        options,
      }),
    });
    closeLoad();
    renderEngine();
    renderModels();
    switchTab("engine");
    toast(`Launching ${m.name}...`);
  } catch (e) {
    toast(`Launch failed: ${e.message}`, 5500);
  }
});

// ---------------------------------------------------------------------------
// Hugging Face Repo Inspector & Downloads
// ---------------------------------------------------------------------------

$("#btn-hf-inspect").addEventListener("click", async () => {
  const repoId = $("#hf-repo-input").value.trim();
  if (!repoId) return;
  const out = $("#hf-inspect-results");
  out.innerHTML = `<p class="muted">Inspecting <code>${esc(repoId)}</code>...</p>`;
  try {
    const res = await api("/api/hf/inspect", { method: "POST", body: JSON.stringify({ repo_id: repoId }) });
    if (!res.files.length) {
      out.innerHTML = `<p class="muted">No <code>.basalt</code>, <code>.rad</code>, <code>.scout</code>, or <code>.gguf</code> files found in ${esc(repoId)}.</p>`;
      return;
    }
    out.innerHTML = res.files.map((f) => `
      <div class="card-inset row between mt">
        <div><strong>${esc(f.path)}</strong> <span class="muted">(${f.size_gib} GiB)</span></div>
        <button class="btn btn-primary" data-dl-repo="${esc(repoId)}" data-dl-file="${esc(f.path)}">Download</button>
      </div>
    `).join("");
  } catch (e) {
    out.innerHTML = `<p class="muted" style="color:var(--bad)">Error: ${esc(e.message)}</p>`;
  }
});

$("#hf-inspect-results").addEventListener("click", async (ev) => {
  const btn = ev.target.closest("button[data-dl-repo]");
  if (!btn) return;
  try {
    await api("/api/downloads", {
      method: "POST",
      body: JSON.stringify({ repo_id: btn.dataset.dlRepo, files: [btn.dataset.dlFile] }),
    });
    toast(`Queued download: ${btn.dataset.dlFile}`);
    pollJobs();
  } catch (e) { toast(`Download failed: ${e.message}`); }
});

function renderDownloads() {
  const list = $("#downloads-list");
  const active = state.downloads.filter((j) => j.status === "downloading" || j.status === "queued").length;
  const badge = $("#dl-count");
  badge.textContent = String(active);
  badge.hidden = active === 0;

  if (!state.downloads.length) {
    list.innerHTML = `<p class="muted">No downloads yet.</p>`;
    return;
  }
  list.innerHTML = state.downloads.slice().reverse().map((j) => `
    <div class="card-inset">
      <div class="row between">
        <div><strong>${esc(j.repo_id)}</strong> — <code>${esc(j.current_file)}</code></div>
        <div class="row">
          <span class="tag">${esc(j.status.toUpperCase())} (${j.percent}%)</span>
          ${(j.status === "downloading" || j.status === "queued") ? `<button class="btn btn-danger" data-cancel-dl="${esc(j.id)}">Cancel</button>` : ""}
        </div>
      </div>
      <div class="progress mt"><div style="width:${j.percent}%"></div></div>
      ${j.error ? `<p class="muted mt" style="color:var(--bad)">${esc(j.error)}</p>` : ""}
    </div>
  `).join("");
}

$("#downloads-list").addEventListener("click", async (ev) => {
  const btn = ev.target.closest("button[data-cancel-dl]");
  if (!btn) return;
  await api(`/api/downloads/${btn.dataset.cancelDl}`, { method: "DELETE" });
  pollJobs();
});

// ---------------------------------------------------------------------------
// First-Run Setup & Local Convertible Checkpoints Discovery
// ---------------------------------------------------------------------------

function renderCheckpointList(container, items) {
  if (!items.length) {
    container.innerHTML = `<p class="muted">No unconverted Hugging Face <code>safetensors</code> or <code>.gguf</code> checkpoints found in your configured folders.</p>`;
    return;
  }
  container.innerHTML = items.map((c) => `
    <div class="card-inset">
      <div class="row between">
        <div>
          <strong>${esc(c.name)}</strong>
          <span class="tag">${esc(c.arch)}</span>
          <span class="tag">${c.size_gib} GiB</span>
        </div>
        <div class="row">
          <select data-conv-target="${esc(c.id)}">
            <option value="cuda" ${c.recommended_target === "cuda" ? "selected" : ""}>CUDA (.basalt)</option>
            <option value="hip" ${c.recommended_target === "hip" ? "selected" : ""}>HIP / Strix Halo (.rad)</option>
            <option value="scout">Scout Map (.scout)</option>
          </select>
          <button class="btn btn-primary" data-start-conv="${esc(c.id)}">Convert</button>
        </div>
      </div>
      <p class="muted mt"><code>${esc(c.path)}</code> → Output: <code>${esc(c.suggested_out_name)}</code></p>
    </div>
  `).join("");
}

async function scanCheckpoints() {
  $("#discover-list").innerHTML = `<p class="muted">Scanning local folders and Hugging Face cache...</p>`;
  try {
    const res = await api("/api/discover");
    state.discovered = res.checkpoints || [];
    renderCheckpointList($("#discover-list"), state.discovered);
    renderCheckpointList($("#wizard-discover"), state.discovered);
  } catch (e) {
    $("#discover-list").innerHTML = `<p class="muted" style="color:var(--bad)">Scan failed: ${esc(e.message)}</p>`;
  }
}

async function handleConvertClick(ev) {
  const btn = ev.target.closest("button[data-start-conv]");
  if (!btn) return;
  const id = btn.dataset.startConv;
  const item = state.discovered.find((x) => x.id === id);
  if (!item) return;
  const sel = ev.currentTarget.querySelector(`select[data-conv-target="${id}"]`);
  const target = sel ? sel.value : item.recommended_target;
  const ext = target === "hip" ? "rad" : target === "scout" ? "scout" : "basalt";
  const baseName = item.name.replace(/[/\\]/g, "-").replace(/\.gguf$/i, "");
  const outName = baseName.toLowerCase().includes("mmascout") ? `${baseName}.${ext}` : `${baseName}-MMAScout.${ext}`;
  try {
    await api("/api/convert", {
      method: "POST",
      body: JSON.stringify({
        source_path: item.path,
        source_kind: item.source_kind,
        target,
        out_name: outName,
      }),
    });
    toast(`Started converting ${item.name} → ${outName}`);
    $("#wizard-modal").hidden = true;
    switchTab("convert");
    pollJobs();
  } catch (e) {
    toast(`Conversion failed to start: ${e.message}`, 5500);
  }
}

$("#discover-list").addEventListener("click", handleConvertClick);
$("#wizard-discover").addEventListener("click", handleConvertClick);
$("#btn-scan-checkpoints").addEventListener("click", scanCheckpoints);

function renderConversions() {
  const list = $("#conversions-list");
  const running = state.conversions.filter((j) => j.status === "running").length;
  const badge = $("#conv-count");
  badge.textContent = String(running);
  badge.hidden = running === 0;

  if (!state.conversions.length) {
    list.innerHTML = `<p class="muted">No conversion jobs started in this session.</p>`;
    return;
  }
  list.innerHTML = state.conversions.slice().reverse().map((j) => `
    <div class="card-inset">
      <div class="row between">
        <div><strong>${esc(j.target.toUpperCase())}</strong> → <code>${esc(j.out_path)}</code></div>
        <div class="row">
          <span class="tag">${esc(j.status.toUpperCase())}</span>
          ${j.status === "running" ? `<button class="btn btn-danger" data-cancel-conv="${esc(j.id)}">Stop</button>` : ""}
        </div>
      </div>
      <pre class="logbox mt" style="height:140px">${esc((j.logs || []).join("\n"))}</pre>
    </div>
  `).join("");
}

$("#conversions-list").addEventListener("click", async (ev) => {
  const btn = ev.target.closest("button[data-cancel-conv]");
  if (!btn) return;
  await api(`/api/conversions/${btn.dataset.cancelConv}`, { method: "DELETE" });
  pollJobs();
});

// ---------------------------------------------------------------------------
// First-Run Wizard
// ---------------------------------------------------------------------------

function openWizard() {
  const hw = state.hardware;
  if (hw) {
    const gpu = hw.nvidia_gpus?.length ? hw.nvidia_gpus[0].name : hw.amd_gpus?.length ? hw.amd_gpus[0].name : "CPU";
    $("#wizard-hw").innerHTML = `
      <strong>Detected Hardware:</strong> ${esc(gpu)} · Primary Backend: <code>${esc(hw.primary_backend.toUpperCase())}</code> ·
      RAM: <strong>${hw.ram_total_gib} GiB</strong> · Disk Free: <strong>${hw.disk_free_gib} GiB</strong><br/>
      <span class="muted">Output folder: <code>${esc(hw.download_dir)}</code></span>
    `;
  }
  $("#wizard-modal").hidden = false;
  scanCheckpoints();
}

async function completeSetup() {
  $("#wizard-modal").hidden = true;
  $("#setup-banner").hidden = true;
  state.config = await api("/api/config", { method: "POST", body: JSON.stringify({ setup_completed: true }) });
}

$("#btn-open-wizard").addEventListener("click", openWizard);
$("#btn-close-wizard").addEventListener("click", () => { $("#wizard-modal").hidden = true; });
$("#btn-wizard-done").addEventListener("click", completeSetup);
$("#btn-dismiss-banner").addEventListener("click", completeSetup);
$("#btn-wizard-hf").addEventListener("click", async () => {
  await completeSetup();
  switchTab("hf");
});

// ---------------------------------------------------------------------------
// Engine Logs & Chat Test
// ---------------------------------------------------------------------------

$("#btn-stop-engine").addEventListener("click", async () => {
  state.engine = await api("/api/engine/stop", { method: "POST" });
  renderEngine();
  renderModels();
  toast("Engine stopped.");
});

async function sendChat() {
  const input = $("#chat-input");
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  const hist = $("#chat-history");
  hist.innerHTML += `<div class="msg msg-user">${esc(text)}</div>`;
  const pending = document.createElement("div");
  pending.className = "msg msg-bot";
  pending.textContent = "Thinking...";
  hist.appendChild(pending);
  hist.scrollTop = hist.scrollHeight;
  try {
    const res = await api("/api/chat", { method: "POST", body: JSON.stringify({ prompt: text }) });
    const reply = res.choices?.[0]?.message?.content || JSON.stringify(res);
    pending.textContent = reply;
  } catch (e) {
    pending.textContent = `Error: ${e.message}`;
  }
  hist.scrollTop = hist.scrollHeight;
}

$("#btn-chat-send").addEventListener("click", sendChat);
$("#chat-input").addEventListener("keydown", (e) => { if (e.key === "Enter") sendChat(); });

// ---------------------------------------------------------------------------
// Settings & Filters
// ---------------------------------------------------------------------------

function populateSettings() {
  if (!state.config) return;
  $("#set-model-dirs").value = (state.config.model_dirs || []).join("\n");
  $("#set-download-dir").value = state.config.download_dir || "";
  $("#set-scan-hf").checked = state.config.scan_hf_cache !== false;
}

$("#btn-save-settings").addEventListener("click", async () => {
  const dirs = $("#set-model-dirs").value.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
  const dl = $("#set-download-dir").value.trim();
  const scanHf = $("#set-scan-hf").checked;
  state.config = await api("/api/config", {
    method: "POST",
    body: JSON.stringify({ model_dirs: dirs, download_dir: dl, scan_hf_cache: scanHf }),
  });
  $("#settings-saved-msg").textContent = "Saved!";
  setTimeout(() => { $("#settings-saved-msg").textContent = ""; }, 2500);
  refreshAll();
});

$("#btn-save-hf-token").addEventListener("click", async () => {
  const tok = $("#set-hf-token").value.trim();
  if (!tok) return;
  try {
    const res = await api("/api/hf/token", { method: "POST", body: JSON.stringify({ token: tok }) });
    $("#set-hf-token").value = "";
    toast(res.logged_in ? `Signed in as ${res.user}` : "Token saved.");
    refreshAll();
  } catch (e) { toast(`Token error: ${e.message}`); }
});

$("#model-filters").addEventListener("click", (ev) => {
  const chip = ev.target.closest("button[data-filter]");
  if (!chip) return;
  state.filter = chip.dataset.filter;
  $$("#model-filters .chip").forEach((c) => c.classList.toggle("active", c === chip));
  renderModels();
});

$("#model-search").addEventListener("input", (ev) => {
  state.search = ev.target.value;
  renderModels();
});

$("#btn-refresh-models").addEventListener("click", refreshAll);

// ---------------------------------------------------------------------------
// Polling & Bootstrap
// ---------------------------------------------------------------------------

async function pollJobs() {
  try {
    const [dl, conv, st, logs] = await Promise.all([
      api("/api/downloads"),
      api("/api/conversions"),
      api("/api/engine/status"),
      api("/api/engine/logs"),
    ]);
    const prevDlDone = state.downloads.filter((x) => x.status === "completed").length;
    const prevConvDone = state.conversions.filter((x) => x.status === "completed").length;
    state.downloads = dl.jobs || [];
    state.conversions = conv.jobs || [];
    state.engine = st;
    renderDownloads();
    renderConversions();
    renderEngine();
    const box = $("#engine-logs");
    if (box) {
      box.textContent = (logs.logs || []).join("\n");
      box.scrollTop = box.scrollHeight;
    }
    if (
      state.downloads.filter((x) => x.status === "completed").length > prevDlDone ||
      state.conversions.filter((x) => x.status === "completed").length > prevConvDone
    ) {
      refreshAll();
    }
  } catch { /* ignore transient poll errors */ }
}

async function refreshAll() {
  try {
    const [cfg, data] = await Promise.all([api("/api/config"), api("/api/models")]);
    state.config = cfg;
    state.hardware = data.hardware;
    state.models = data.models || [];
    state.engine = data.engine;
    renderHeader();
    renderEngine();
    renderModels();
    populateSettings();
    if (!cfg.setup_completed) {
      $("#setup-banner").hidden = false;
    }
  } catch (e) {
    toast(`Failed to load state: ${e.message}`);
  }
}

(async () => {
  await refreshAll();
  await pollJobs();
  if (state.config && !state.config.setup_completed) {
    openWizard();
  }
  setInterval(pollJobs, 2500);
})();
