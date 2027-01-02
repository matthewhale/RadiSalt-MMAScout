"""Auto-publish the MMAScout Benchmark Shootout & Frontier Comparison Canvas to GitHub Pages (docs/index.html).

Reads live results from benchmarks/results/ (including frontier_hard_gauntlet.json and harbor_tb/*/result.json),
embeds them with ISO timestamps + Run History timeline, and writes a clean, standalone docs/index.html.
Run anytime after a new benchmark:
    python tools/publish_dashboard.py
"""
from __future__ import annotations

import html
import json
import math
import sys
import re
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import engine_label, origin_of  # noqa: E402
import idea_log  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_dataset  # noqa: E402
import frontier_compare  # noqa: E402

RESULTS_DIR = ROOT / "benchmarks" / "results"
DOCS_OUT = ROOT / "docs" / "index.html"

BENCH_ROWS = [
    {"order": 0, "latest": True, "short": "MMAScout-NV M5", "label": "MMAScout-Nvidia.exe · Mistral-5-Nano IQ2_XS + 2L MXFP4 (TB 2.0: 4/5 clean = 80%, 4/8 scored = 50%, 2.07M tok)", "family": "nemochonk", "hw": "5060ti-16g-64g", "hwLabel": "RTX 5060 Ti 16G + 64G RAM", "engine": "MMAScout-Nvidia.exe (sm_80..120)", "packGib": 37.99, "vramMib": 15563, "tps1": 72.2, "tps4": 154.0, "ifeval": 100, "gsm": 96.0, "he": 96.0, "heTok": 690, "tone": "ok"},
    {"order": 1, "latest": True, "short": "M5 IQ2_XS+2L", "label": "Mistral-5-Nano IQ2_XS + 2L MXFP4 (MMQ Prefill)", "family": "nemochonk", "hw": "5060ti-16g-64g", "hwLabel": "RTX 5060 Ti 16G + 64G RAM", "engine": "RadiSalt CUDA (basalt.exe)", "packGib": 37.99, "vramMib": 14988, "tps1": 95.0, "tps4": 204.0, "ifeval": 100, "gsm": 96.0, "he": 96.0, "heTok": 690, "tone": "ok"},
    {"order": 2, "latest": True, "short": "M5 IQ2_XXS+2L", "label": "Mistral-5-Nano UD-IQ2_XXS + 2L MXFP4 (.basalt)", "family": "nemochonk", "hw": "5060ti-16g-64g", "hwLabel": "RTX 5060 Ti 16G + 64G RAM", "engine": "RadiSalt CUDA (basalt.exe)", "packGib": 35.83, "vramMib": 14247, "tps1": 86.9, "tps4": 206.3, "ifeval": 100, "gsm": 96.0, "he": 98.0, "heTok": 720, "tone": "ok"},
    {"order": 3, "latest": True, "short": "DS-V4.1 552B+2L", "label": "DeepSeek-V4.1-Flash 552B UD-IQ1_M + 2L MXFP4 (NVMe SSD)", "family": "deepseek", "hw": "5060ti-16g-64g", "hwLabel": "RTX 5060 Ti 16G + 64G RAM", "engine": "RadiSalt CUDA (NVMe)", "packGib": 256.74, "vramMib": 14662, "tps1": 2.1, "tps4": None, "tps4Note": "1-slot (SSD)", "ifeval": 100, "gsm": 93.8, "he": 100.0, "heTok": 277, "tone": "info"},
    {"order": 4, "latest": True, "short": "Q4-35B NVFP4+2L", "label": "Qwen4-35B NVFP4 + 2L MXFP8 (0,1,38,39)", "family": "qwen4-35b", "hw": "5060ti-16g-64g", "hwLabel": "RTX 5060 Ti 16G + 64G RAM", "engine": "RadiSalt CUDA (basalt.exe)", "packGib": 35.19, "vramMib": 14872, "tps1": 136.6, "tps4": 250.1, "ifeval": 100, "gsm": 98.0, "he": 98.0, "heTok": 343, "tone": "ok"},
    {"order": 5, "latest": True, "short": "QFN IQ1_S+2L", "label": "Qwen4-Flash-Next UD-IQ1_S + 2L MXFP8 (0,1,46,47)", "family": "qfn", "hw": "5060ti-16g-64g", "hwLabel": "RTX 5060 Ti 16G + 64G RAM", "engine": "RadiSalt CUDA (basalt.exe)", "packGib": 71.00, "vramMib": 14850, "tps1": 56.7, "tps4": 88.0, "ifeval": 100, "gsm": 98.0, "he": 98.0, "heTok": 591, "tone": "ok"},
    {"order": 6, "latest": True, "short": "Mistral-5 MXFP4", "label": "Mistral-5-Nano Native MXFP4 (Reference)", "family": "nemochonk", "hw": "5060ti-16g-64g", "hwLabel": "RTX 5060 Ti 16G + 64G RAM", "engine": "RadiSalt CUDA (basalt.exe)", "packGib": 55.15, "vramMib": 13632, "tps1": 29.3, "tps4": 100.9, "ifeval": 100, "gsm": 98.0, "he": 100.0, "heTok": 665, "tone": "ok"},
    {"order": 7, "latest": True, "short": "Strix Q4-35B RAD2", "label": "Qwen4-35B-A3B Hybrid RAD2 (w4nl+I8+BF16, 14/14 AIME 2026)", "family": "qwen4-35b", "hw": "strix-halo-128g", "hwLabel": "AMD Strix Halo 128G Unified", "engine": "Radiance HIP (Win Port)", "packGib": 39.58, "vramMib": 40530, "tps1": 62.0, "tps4": 145.0, "ifeval": 100, "gsm": 98.0, "he": 98.0, "heTok": 340, "tone": "info"},
    {"order": 8, "latest": False, "short": "Q4-35B NVFP4 0L", "label": "Qwen4-35B NVFP4 (0L Baseline)", "family": "qwen4-35b", "hw": "5060ti-16g-64g", "hwLabel": "RTX 5060 Ti 16G + 64G RAM", "engine": "RadiSalt CUDA (basalt.exe)", "packGib": 32.02, "vramMib": 14680, "tps1": 142.0, "tps4": 265.0, "ifeval": 100, "gsm": 94.0, "he": 94.0, "heTok": 390, "tone": ""},
    {"order": 9, "latest": False, "short": "Q4-35B IQ1_S+2L", "label": "Qwen4-35B UD-IQ1_S + 2L MXFP8 Bookends", "family": "qwen4-35b", "hw": "5060ti-16g-64g", "hwLabel": "RTX 5060 Ti 16G + 64G RAM", "engine": "RadiSalt CUDA (basalt.exe)", "packGib": 24.21, "vramMib": 14410, "tps1": 118.4, "tps4": 238.0, "ifeval": 100, "gsm": 96.0, "he": 96.0, "heTok": 385, "tone": "ok"},
    {"order": 10, "latest": False, "short": "Q4-35B IQ1_S 0L", "label": "Qwen4-35B UD-IQ1_S (0L Plain Baseline)", "family": "qwen4-35b", "hw": "5060ti-16g-64g", "hwLabel": "RTX 5060 Ti 16G + 64G RAM", "engine": "RadiSalt CUDA (basalt.exe)", "packGib": 21.84, "vramMib": 14120, "tps1": 124.5, "tps4": 244.0, "ifeval": 94, "gsm": 84.0, "he": 78.0, "heTok": 612, "tone": "bad"},
    {"order": 11, "latest": False, "short": "M5 IQ1_S 0L", "label": "Mistral-5-Nano Plain IQ1_S (0L Overthinking Tax)", "family": "nemochonk", "hw": "5060ti-16g-64g", "hwLabel": "RTX 5060 Ti 16G + 64G RAM", "engine": "llama.cpp (CUDA GGUF)", "packGib": 20.05, "vramMib": 14208, "tps1": 59.3, "tps4": 160.9, "ifeval": 100, "gsm": 80.0, "he": 60.0, "heTok": 2822, "tone": "bad"},
]


HW_MATRIX = [
    ["RTX 5060 Ti 16 GB (Blackwell sm_120)", "MMAScout-Nvidia.exe (.basalt & .gguf)", "Mistral-5 IQ2_XS+2L / Qwen4 NVFP4+2L", "128K–256K (int8 / NVFP4)", "95–136.6 / 204–301 t/s", "Active: Terminal-Bench 2.0 + 1F3B / attn-only tests"],
    ["RTX 3060 Ti 8 GB (Ampere sm_86)", "MMAScout-Nvidia.exe (Unified sm_86)", "Inkling-2-Mini / Qwen4 IQ1_S-2L / NemoChonk GGUF", "32K–64K (int8 KV)", "Native Ampere dispatch", "Next: 1L vs 2L vs 3L Inkling-2-Mini 8 GB sweep"],
    ["GTX 1080 Ti 11 GB (Pascal sm_61)", "MMAScout-Nvidia.exe (CUDA 12.8 sm_61)", "NemoChonk-95B GGUF / Qwen4-35B IQ1_S-2L GGUF", "32K (int8 KV, __dp4a)", "484 GB/s GDDR5X (no llama.cpp)", "Needs CUDA 12.8 fatbinary (sm_61;75;80;86;89;120)"],
    ["AMD Strix Halo 128 GB (RDNA 3.5 gfx1151)", "MMAScout-AMD (Radiance HIP .rad)", "Qwen4-35B BF16-DF2 / DF2 / W4NL-I8 / QFN", "128K–512K (Unified 128 GB)", "Zero PCIe spillover", "Run AA v5.0.2 BF16 vs DF2 ceiling + Mistral-5 .rad"],
]

HF_HUB = [
    ["Mistral-5-Nano-Preview-IQ2_XS-2L-MXFP4-MMAScout.basalt", "40.79 GB", "RTX 5060 Ti / 3060 Ti", "Built locally — Priority #1 Upload"],
    ["Qwen4-35B-A3B-UD-IQ1_S-MX8-Bookends.basalt", "26.00 GB", "RTX 3060 Ti (8 GB) / 5060 Ti", "Built locally — Priority #2 Upload"],
    ["QFN-UD-IQ1_S-MX8-2L.basalt", "76.24 GB", "RTX 5060 Ti + 64 GB RAM", "Built locally — Ready to Upload"],
    ["DeepSeek-V4.1-Flash-1214-UD-IQ1_M-2L-MXFP4-MMAScout.basalt", "275.67 GB", "Consumer RAM + NVMe SSD", "Built locally — Ready to Upload"],
    ["NemoChonk-Nano-95B-A7B-Preview-IQ1_S-MXFP4-2L.gguf", "25.86 GB", "GTX 1080 Ti / RTX 3060 Ti", "Built locally — Ready to Upload"],
    ["11 Existing Packs (AMD .rad x4, NVIDIA .basalt x6, GGUF x1)", "1,180 GB", "All Tiers", "Live on FlopSterStudios/RadiSalt-MMAScout"],
]

BASE_HISTORY = [
{"ts": "2026-12-23 09:00 EST", "tag": "BENCH", "title": "Choice-Point dropped: no gain on Inkling, Mistral or Qwen4", "detail": "Qwen4 over three seeds: Hard-14 baseline 94.4%, temperature 91.9%, draft gate 89.5%. Now testing whether higher-precision layers at each end of Qwen4 add accuracy."},
    {"ts": "2026-12-23 07:07 local", "tag": "BENCH", "title": "GTX 1080 Ti: llama.cpp 61-66 tok/s on Qwen4-35B and Ornith-9B; MMAScout-Pascal 18 tok/s", "detail": "Hard Gauntlet with thinking on: up to 4/8 (Ornith-1.0-9B). MMAScout-Pascal scored 15/16 on a local 16-task proxy with thinking off. GPU testing on that machine is paused after two display driver timeouts."},
    {"ts": "2026-12-23 06:42 EST", "tag": "BENCH", "title": "Strix Halo: Qwen4-35B-A3B DF2 scores 6/8 on the Hard Gauntlet", "detail": "Radiance HIP at 184 tok/s (1 slot) and 443 tok/s (4 slots), 119 W package power. NemoChonk Nano bookend packs measured for throughput; their gauntlet runs are not finished, so they are unscored."},
    {"ts": "2026-12-23 06:05 EST", "tag": "BENCH", "title": "Mistral-5-Nano Choice-Point A/B: no accuracy change", "detail": "Hard-14, SimpleQA-25 and a 100-question MMLU-Pro sample at effort low. Accuracy differences within noise; speeds varied too much between runs to compare."},
    {"ts": "2026-12-23 04:37 EST", "tag": "BENCH", "title": "Inkling-2-Mini effort sweep: low 77%, medium 81%, high 82%, max 82%", "detail": "Same 100 MMLU-Pro questions. Medium takes most of the gain at about 1,700 tokens per question; high and max use about 3,200 and 4,100."},
    {"ts": "2026-12-23 02:30 EST", "tag": "BENCH", "title": "Inkling-2-Mini Choice-Point A/B: none of six settings beat baseline", "detail": "300 MMLU-Pro questions per setting, thinking on. Baseline 82.7%; temperature, draft-gate, no-wait, glue and pivot/modal settings scored 80.7% to 82.7%."},
    {"ts": "2026-12-22 15:25 EST", "tag": "GAUNTLET", "title": "Head-to-Head Hard Gauntlet (8 Problems) vs Frontier", "detail": "Ran Claude Opus 5.6 (8/8), Claude Sonnet 5.6 (8/8), GPT-6.3 Astra (7/8), Grok 4.7 (7/8), and Local MMAScout Mistral-5-Nano IQ2_XS+2L with identical deterministic Python grading."},
    {"ts": "2026-12-22 15:16 EST", "tag": "ENGINE", "title": "Unified Direct GGUF v3 Bridge + Zero llama.cpp Routing", "detail": "Wired direct GGUF v3 virtual sections into serve/tools/model_file.py and routed both .basalt and .gguf directly into MMAScout-Nvidia.exe inside Studio."},
    {"ts": "2026-12-22 15:13 EST", "tag": "BENCH", "title": "Terminal-Bench 2.0 (10 Tasks, 4-Slot) Launched Live on MMAScout-Nvidia", "detail": "Started live Docker agent benchmark on port 8095; removed artificial max_turns=40 cap, added PYTHONUTF8=1, raised default context to 128K."},
    {"ts": "2026-12-22 14:57 EST", "tag": "UI", "title": "Full MMAScout UI Rebrand + Full-Screen Desktop App", "detail": "Rebranded Engine Web UI and Studio from RadiSalt to MMAScout; added /desktop Edge/Chrome app shell and headless CLI subcommands."},
    {"ts": "2026-12-22 14:20 EST", "tag": "BUILD", "title": "Unified Multi-Arch MMAScout-Nvidia.exe Built (sm_80;86;89;120)", "detail": "Built 699 MB single binary with runtime cluster_pdl dispatch + native C++ GGUF v3 loader; verified 72.2 tok/s cold burst on RTX 5060 Ti."},
    {"ts": "2026-12-22 12:10 EST", "tag": "BENCH", "title": "AA v5.0.2 Official Card Suite on Mistral-5 IQ2_XS+2L", "detail": "Measured 86.0% SimpleQA Non-Hallucination, 56.2% LiveCodeBench v5 (33% Hard), 85.7% AIME 2025-I (6/7), 100% CritPt compile (8/8)."},
    {"ts": "2026-12-21 19:24 EST", "tag": "RELEASE", "title": "GitHub Release v0.1.3 Published (RadiSalt CUDA + Studio)", "detail": "Published separate MMAScout-Studio.exe and RadiSalt-MMAScout-Engine-Setup.exe Windows installers (zero Git required). Earlier shootout stats above were run on RadiSalt CUDA (basalt.exe) and llama.cpp CUDA."},
    {"ts": "2026-12-20", "tag": "BENCH", "title": "RadiSalt CUDA (basalt.exe) Bookend Sweeps + 29/30 AIME 2026", "detail": "Verified 29/30 (96.7%) AIME 2026 on Qwen4-35B-A3B NVFP4 (RTX 5060 Ti 16 GB), IQ1_S+2L bookend recovery, and Gen 6 SharedKvRadixCache PCIe DMA hot-swap."},
    {"ts": "2026-12-18", "tag": "ORIGIN", "title": "AMD Strix Halo Radiance HIP Port to Windows (MMAScout v0.7–v0.10)", "detail": "Ported Radiance 2.10.1 (.rad / RAD2) to Windows on AMD Strix Halo (gfx1151, 128 GB unified memory); built Swarm-KV unified shared cache (16+ concurrent agents @ 262K ctx) and verified 14/14 AIME 2026 on Qwen4-35B hybrid RAD2."},
]


def load_gauntlet() -> dict:
    p = RESULTS_DIR / "frontier_hard_gauntlet.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": "MMAScout Hard Gauntlet v1 (8 problems)",
        "results": [
            {"model": "Claude Opus 5.6 (High)", "provider": "Anthropic", "passed": 8, "total": 8, "pct": 100.0, "checks": {f"q{i}": {"pass": True} for i in range(1, 9)}},
            {"model": "Claude Sonnet 5.6 (High)", "provider": "Anthropic", "passed": 8, "total": 8, "pct": 100.0, "checks": {f"q{i}": {"pass": True} for i in range(1, 9)}},
            {"model": "OpenAI GPT-6.3 Astra (High)", "provider": "OpenAI", "passed": 7, "total": 8, "pct": 87.5, "checks": {f"q{i}": {"pass": i != 2} for i in range(1, 9)}},
            {"model": "xAI Grok 4.7 (High)", "provider": "xAI", "passed": 7, "total": 8, "pct": 87.5, "checks": {f"q{i}": {"pass": i != 2} for i in range(1, 9)}},
        ],
    }


def load_harbor_summary() -> list[dict]:
    out = []
    hb = RESULTS_DIR / "harbor_tb"
    if not any(hb.glob("*/result.json")):  # not on this machine: keep what was last published
        saved = RESULTS_DIR / "dashboard_data.json"
        return json.loads(saved.read_text(encoding="utf-8")).get("harbor", []) if saved.exists() else []
    if hb.exists():
        for rj in sorted(hb.glob("*/result.json")):
            try:
                d = json.loads(rj.read_text(encoding="utf-8"))
                st = d.get("stats") or {}
                ev = next(iter((st.get("evals") or {}).values()), {})
                mean_r = ((ev.get("metrics") or [{}])[0]).get("mean")
                passed = len(((ev.get("reward_stats") or {}).get("reward") or {}).get("1.0", []))
                out.append({
                    "job": rj.parent.name,
                    "started": d.get("started_at"),
                    "updated": d.get("updated_at"),
                    "completed": st.get("n_completed_trials", 0),
                    "total": d.get("n_total_trials", 0),
                    "running": st.get("n_running_trials", 0),
                    "errors": st.get("n_errored_trials", 0),
                    "passed": passed,
                    "mean": mean_r,
                })
            except Exception:
                pass
    return out


def load_ingests() -> list[dict]:
    """The JSON block of every *_TESTING_DATA.md file a test machine pushed; only records marked publish are used."""
    found = []
    for p in sorted(RESULTS_DIR.glob("*_TESTING_DATA.md"), key=lambda p: (not p.name.startswith("STRIX"), p.name)):
        block = re.search(r"```json\s*(\{.*?\})\s*```", p.read_text(encoding="utf-8"), re.S)
        try:
            found.append(json.loads(block.group(1)))
        except (AttributeError, json.JSONDecodeError) as exc:
            print(f"WARNING: skipped {p.name}: no readable JSON block ({exc})")
    return found


NEW_ENGINE_SINCE = "2026-12-23"


def renamed(record: dict) -> dict:
    """A Pascal-engine record measured since the rename is MMAScout-Nvidia-Pascal; older records are left alone."""
    if (record.get("measured") or "") < NEW_ENGINE_SINCE:
        return record
    return {k: v.replace("MMAScout-Pascal", "MMAScout-Nvidia-Pascal") if isinstance(v, str) else v
            for k, v in record.items()}


def ingest_bench_rows(ingests: list[dict]) -> list[dict]:
    rows = []
    for n, d in enumerate(ingests):
        version = d.get("engine_version", "")
        engine = f"{d.get('engine', '').replace(' (.rad)', '')} {version}".strip()
        for i, t in enumerate(renamed(r) for r in d.get("throughput", []) if r.get("publish") and r.get("tps1")):
            own = t.get("engine")
            if own and own.startswith("MMAScout"):
                own = f"{own} {version}".strip()
            rows.append({
                "order": 20 + 20 * n + i, "latest": True,
                "short": t["label"].replace("Strix Halo ", "Strix ").replace("-35B-A3B MMAScout", ""),
                "label": t["label"] + (" (provisional)" if t.get("provisional") else ""), "family": t.get("family", ""),
                "hw": d["hw"], "hwLabel": d.get("hwLabel", d["hw"]), "engine": own or engine,
                "packGib": t.get("pack_gib") or 0.0,
                "vramMib": (t.get("unified_mib") or t.get("vram_mib")) if t.get("memory_publish", True) else None,
                "tps1": t["tps1"], "tps4": t.get("tps4"), "tps4Note": "1-slot" if not t.get("tps4") else None,
                "watts": t.get("watts"), "ifeval": None, "gsm": t.get("gsm8k_50"), "he": t.get("humaneval_50"),
                "heTok": None, "tone": "info",
            })
    return rows


def one_run_per_model(runs) -> list[dict]:
    """Finished, thinking-on runs, one per model: the run given the most thinking, with the other scores listed."""
    groups: dict[str, list[dict]] = {}
    for g in runs:
        if g.get("publish") and g.get("valid") and g.get("thinking") != "off":
            groups.setdefault(g["model"].split(", ")[0], []).append(g)
    chosen = []
    for found in groups.values():
        best = max(found, key=lambda g: g.get("completion_tokens") or 0)
        if len(found) > 1:
            scores = ", ".join(str(g["passed"]) for g in found)
            best = {**best, "model": f"{best['model']} (most thinking of {len(found)} runs: {scores})"}
        chosen.append(best)
    return chosen


def best_setup_per_model(runs: list[dict]) -> list[dict]:
    """One local row per model and machine: highest score, then repeat attempts, worst attempt, newest, fastest."""
    def rank(r):
        attempts = r.get("attempts") or []
        return (r["passed"], len(attempts), min(attempts, default=0), r.get("measured") or "",
                -(r.get("elapsed_s") or 0))

    best: dict[tuple, dict] = {}
    for r in runs:
        name = build_dataset.family({"model": r["model"]})
        key = (r["provider"], r["model"] if name == "Other" else name)
        if key not in best or rank(r) > rank(best[key]):
            best[key] = r
    return sorted(best.values(), key=rank, reverse=True)


def gauntlet_with_local(gauntlet: dict, ingests: list[dict], pascal: dict) -> dict:
    """Frontier rows as published, then the best local setup of each model on each machine."""
    local = [r for r in gauntlet["results"] if r["provider"].startswith("Local")]
    others = [r for r in gauntlet["results"] if not r["provider"].startswith("Local")]
    others = sorted(others + frontier_compare.gauntlet(), key=lambda r: -r["passed"])
    def stamped(d, g):   # every local row says which engine and whose build
        engine = g.get("engine") or f"{d.get('engine', '')} {d.get('engine_version', '')}".strip()
        return {**g, "engine": engine, "engine_build": g.get("engine_build") or d.get("engine_build")}

    for g in one_run_per_model(renamed(stamped(d, g)) for d in ingests for g in d.get("gauntlet", [])):
            local.append({"model": g["model"], "provider": g["provider"], "passed": g["passed"], "total": g["total"],
                          "pct": g.get("pct") or round(100 * g["passed"] / g["total"], 1),
                          "engine": g.get("engine"), "engine_build": g.get("engine_build"),
                          "checks": {k: {"pass": v} for k, v in (g.get("checks") or {}).items()}})
    path = RESULTS_DIR / "local_gauntlet_5060ti.json"
    if path.exists():
        local += json.loads(path.read_text(encoding="utf-8"))["results"]
    scored = [a for a in pascal.get("gauntlet", []) if a.get("passed") is not None]
    if scored:
        local.append({"model": f"MMAScout-Nvidia-Pascal · {pascal['model']} (GTX 1080 Ti 11 GB)", "provider": "Local (Pascal)", "engine": pascal.get("engine"),
                      "passed": scored[0]["passed"], "total": 8, "pct": scored[0]["pct"], "checks": scored[0]["checks"]})
    best = [dict(r, detail=f"{engine_label(r.get('engine'), None, r.get('engine_build'))} · {origin_of(r['model'])}")
            for r in best_setup_per_model(local)]
    return {**gauntlet, "results": others + best}


def load_pascal() -> dict:
    """Result pushed by benchmarks/run_pascal_1080ti.py from the GTX 1080 Ti machine."""
    p = RESULTS_DIR / "pascal_1080ti.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def pascal_bench_rows(pascal: dict) -> list[dict]:
    if not pascal.get("tps1"):
        return []
    return [{
        "order": 40, "latest": True, "short": "1080Ti Q4-35B", "label": f"{pascal['model']} ({pascal['context'] // 1024}K context)",
        "family": "qwen4-35b", "hw": "1080ti-11g", "hwLabel": f"{pascal['gpu'].replace('NVIDIA GeForce ', '')} 11G",
        "engine": pascal["engine"], "packGib": pascal.get("pack_gib") or 0.0, "vramMib": pascal.get("peak_vram_mib"),
        "tps1": pascal["tps1"], "tps4": None, "tps4Note": "1-slot", "watts": None, "ifeval": None, "gsm": None,
        "he": None, "heTok": None, "tone": "info",
    }]


def explore_rows(records: list[dict]) -> list[dict]:
    """The dataset reduced to what the model-family table shows."""
    rows = []
    for r in records:
        if not r.get("in_current_source", True):
            continue
        score = f'{r["score_pct"]:g}%' if r.get("score_pct") is not None else ""
        if r.get("passed") is not None:
            score += f' ({r["passed"]}/{r["n"]})'
        versus = ""
        if "diff_pts" in r:
            versus = f'{r["diff_pts"]:+g} pts vs {r["baseline_score_pct"]:g}%'
            if "gained" in r:
                versus += f', +{r["gained"]}/-{r["lost"]}: {r["result"]}'
        speed = f'{r["tok_s"]:g}' if r.get("tok_s") else ""
        if r.get("tps1"):
            speed = f'{r["tps1"]:g}' + (f' / {r["tps4"]:g}' if r.get("tps4") else "")
        what = r.get("change") or ""
        if r.get("effort") and r.get("type") != "reasoning effort" and f'effort {r["effort"]}' not in what:
            what = f'{what}, effort {r["effort"]}'.strip(", ")
        if r.get("stage"):
            what = f'{what} [{r["stage"]}]'.strip()
        kind = r["kind"] if r["kind"] != "test" else r.get("type", "test")
        found = re.search(r"MMLU-Pro|SimpleQA|HLE|AIME|GSM8K|HumanEval|IFEval|LiveCodeBench|Terminal-Bench|GPQA",
                          r.get("suite") or "")
        frontier = r["family"] in ("Claude Opus", "Claude Sonnet", "GPT", "Grok", "Gemini", "DeepSeek V4.1 Flash")
        if kind == "published":
            what = f'published by {r["publisher"]} ({r["source_type"]})' + (f', {r["settings"]}' if r.get("settings") else "")
        ratio = r.get("score_x_tok")
        if ratio is None and r.get("score_pct") is not None and r.get("tok_s"):
            ratio = round(r["score_pct"] * r["tok_s"] / 100, 1)
        rows.append({"b": found[0] if found else "", "u": r.get("url", ""), "f": r["family"], "k": kind, "s": r.get("suite") or ("Speed (tok/s, 1 / 4 requests)" if r["kind"] == "speed" else ""),
                     "m": r.get("model", ""), "w": what, "e": " · ".join(x for x in (r.get("engine") or r.get("provider", ""), r.get("origin")) if x),
                     "h": r.get("machine", ""), "sc": score, "p": r.get("score_pct"), "v": versus, "t": speed,
                     "rx": f"{ratio:g}" if ratio is not None else "", "rn": ratio,
                     "kn": r.get("knowledge", ""), "ma": r.get("math", ""), "la": r.get("language", ""),
                     "d": r.get("measured") or r.get("published") or "", "src": r["source_file"],
                     "g": (f'{r["screen_score"]} - {r["screen"]}' if r.get("screen_score") is not None else r.get("screen", "")),
                     "mem": " / ".join(x for x in (
                         f'{r["vram_mib"] / 1024:.1f} GB VRAM' if r.get("vram_mib") else "",
                         f'+{r["ram_added_gib"]:g} GB RAM' if r.get("ram_added_gib") is not None else "",
                         f'{r["drive_read_gib"]:g} GB read' if r.get("drive_read_gib") is not None else "") if x),
                     "c": int(frontier) if kind == "published" else
                          1 if str(r.get("provider", "")) and not str(r.get("provider", "")).startswith("Local") else 0})
    return rows


EXPLORE_JS = """
<script>
(function () {
  const rows = JSON.parse(document.getElementById('explore-data').textContent);
  const fam = document.getElementById('x-family'), kind = document.getElementById('x-kind'),
        cloud = document.getElementById('x-cloud'), body = document.getElementById('x-body'),
        screen = document.getElementById('x-screen'),
        count = document.getElementById('x-count');
  const add = (sel, values) => values.forEach(v => sel.add(new Option(v, v)));
  add(fam, [...new Set(rows.map(r => r.f))].sort());
  add(kind, [...new Set(rows.map(r => r.k))].sort());
  const repo = 'https://github.com/matthewhale/RadiSalt-MMAScout/blob/main/';
  const keys = ['s', 'm', 'w', 'sc', 'rx', 't', 'kn', 'ma', 'la', 'v', 'mem', 'g', 'e', 'h', 'd'], order = {col: 4, dir: -1};
  [...body.closest('table').tHead.rows[0].cells].slice(0, keys.length).forEach((th, i) => {
    th.style.cursor = 'pointer'; th.title = 'Click to sort';
    th.addEventListener('click', () => {
      order.dir = order.col === i ? -order.dir : (['sc', 'rx', 't', 'kn', 'ma', 'la', 'g', 'd'].includes(keys[i]) ? -1 : 1);
      order.col = i; draw();
    });
  });
  function draw() {
    const mine = rows.filter(r => (!fam.value || r.f === fam.value) && (!kind.value || r.k === kind.value) &&
      (screen.value !== 'hide' || !r.g.includes('failed')) && (screen.value !== 'only' || r.g.includes('passed')));
    const suites = new Set(mine.map(r => r.s));
    const benches = new Set(mine.map(r => r.b).filter(Boolean));
    const extra = fam.value && cloud.checked ? rows.filter(r => r.c && r.f !== fam.value &&
      (suites.has(r.s) || (r.k === 'published' && benches.has(r.b)))) : [];
    const shown = mine.concat(extra);
    const key = keys[order.col ?? 4], num = v => { const n = parseFloat(v); return Number.isNaN(n) ? -Infinity : n; };
    shown.sort((a, b) => order.dir * (['sc', 'rx', 't', 'kn', 'ma', 'la', 'g'].includes(key) ? num(a[key]) - num(b[key])
      : String(a[key]).localeCompare(String(b[key]))));
    body.textContent = '';
    for (const r of shown) {
      const tr = body.insertRow();
      if (r.c) tr.style.color = 'var(--info)';
      for (const key of keys) tr.insertCell().textContent = r[key] ?? '';
      const a = document.createElement('a');
      a.href = r.u || repo + r.src; a.textContent = r.u ? new URL(r.u).hostname : r.src.split('/').pop();
      tr.insertCell().appendChild(a);
    }
    count.textContent = mine.length + ' results' + (extra.length ? ', plus ' + extra.length + ' frontier rows on the same tests' : '');
  }
  [fam, kind, cloud, screen].forEach(el => el.addEventListener('change', draw));
  draw();
})();
</script>
"""


MATH_TYPES = (
    ("math-01", "Divisible"), ("math-02", "Remainder"), ("math-03", "Paths"), ("math-04", "Recurrence"),
    ("math-05", "Remainders"), ("math-06", "Factorial"), ("math-07", "Coins"), ("math-08", "Primes"),
    ("math-09", "Percents"), ("math-10", "Matrix"), ("math-11", "Dice"), ("math-12", "Palindromes"),
)


def math_section() -> str:
    """Probe math by question type, plus the longer math tests already measured."""
    rows = []
    for path in sorted((RESULTS_DIR / "quick_screen").glob("*/*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("method") and not str(d["method"]).startswith(("Baseline", "Repeat of")):
            continue
        runs = d.get("runs") or []
        if not runs or runs[0].get("right") is None:
            continue
        run = runs[build_dataset.pick_settings.reference_index(runs)]
        marks = {item["id"]: ("1" if item.get("ok") else "0") for item in run.get("items") or []}
        math = (run.get("by_kind") or {}).get("math", "")
        pack = Path(d.get("pack") or "").name or "pack not recorded"
        tested = f'{d.get("model", "")} · {pack} · {d.get("engine", "")} {d.get("engine_version") or ""}'.strip()
        rows.append([tested, d.get("model", ""), math] + [marks.get(ident, "—") for ident, _ in MATH_TYPES])
    longer = []
    for ref in frontier_compare.references():
        for t in ref["tests"]:
            if t["status"] != "complete":
                continue
            if t["key"] == "probe":
                marks = dict(zip(t["ids"], t["per_item"]))
                hits = [marks[i] for i, _ in MATH_TYPES]
                rows.insert(0, [f'{ref["model"]} · {ref["provider"]}', ref["model"], f'{hits.count("1")}/{len(hits)}', *hits])
            ask = {"gsm8k": ("GSM8K-100", "grade-school word problems"), "aime": ("AIME 2026", "contest integers")}.get(t["key"])
            if ask:
                longer.append([ref["model"], ask[0], f'{t["passed"]}/{t["n"]}', f'{t["score_pct"]:g}%', ask[1]])
    for name, title, ask in (
        ("qwen4_mx8_gsm8k100.json", "GSM8K-100", "grade-school word problems"),
        ("qwen4_mx8_aime2026_full.json", "AIME 2026", "contest integers"),
    ):
        path = RESULTS_DIR / name
        if path.exists():
            g = json.loads(path.read_text(encoding="utf-8"))
            longer.append([g.get("model", name), title, f'{g["passed"]}/{g["total"]}', f'{g["pct"]:g}%', ask])
    gauntlet = RESULTS_DIR / "local_gauntlet_5060ti.json"
    gauntlet_rows = [[g["model"], f'{g["passed"]}/{g["total"]}',
                      *["1" if g["checks"][q]["pass"] else "0" for q in ("q1", "q4", "q7", "q8")]]
                     for g in frontier_compare.gauntlet()]
    if gauntlet.exists():
        for item in json.loads(gauntlet.read_text(encoding="utf-8"))["results"]:
            checks = item.get("checks") or {}
            marks = []
            for key in ("q1", "q4", "q7", "q8"):
                got = checks.get(key)
                marks.append("—" if got is None else ("1" if (got.get("pass") if isinstance(got, dict) else got) else "0"))
            gauntlet_rows.append([item["model"].split("·")[-1].split("(")[0].strip(), f'{item["passed"]}/{item["total"]}', *marks])
    if not rows and not longer:
        return ""
    head = "".join(f"<th>{html.escape(h)}</th>" for h in ("What was tested", "Model", "Math", *[name for _, name in MATH_TYPES]))
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>" for row in rows)
    longer_body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>" for row in longer)
    gauntlet_body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>" for row in gauntlet_rows)
    return (
        '<div class="section"><h2 style="margin-bottom:8px;">Math, by question type</h2>'
        '<div class="sub" style="margin-bottom:10px;">Each quick-screen math question is one type. 1 is right, 0 is a miss, '
        "and a dash means the run stopped before that question. A 32-question screen reaches the first eight types. "
        "GSM8K-100, AIME 2026, and the Hard Gauntlet math questions are separate measured tests.</div>"
        f'<div class="tbl-wrap" style="max-height:480px;overflow:auto;"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
        '<h2 style="margin:18px 0 8px;">Longer math tests</h2>'
        '<div class="tbl-wrap"><table><thead><tr><th>Model</th><th>Test</th><th>Right</th><th>Score</th><th>What it asks</th></tr></thead>'
        f"<tbody>{longer_body}</tbody></table></div>"
        '<h2 style="margin:18px 0 8px;">Hard Gauntlet math questions</h2>'
        '<div class="tbl-wrap"><table><thead><tr><th>Model</th><th>Gauntlet</th><th>Count</th><th>Sequence</th><th>Grid</th><th>Primes</th></tr></thead>'
        f"<tbody>{gauntlet_body}</tbody></table></div></div>"
    )


def explore_section(rows: list[dict]) -> str:
    if not rows:
        return ""
    head = "".join(f"<th>{h}</th>" for h in ("Test", "Model / pack", "What was run", "Score", "Score × tok/s",
                                             "tok/s", "Knowledge", "Math", "Language", "Against baseline",
                                             "Memory / drive", "5-min screen", "Engine", "Hardware",
                                             "Measured", "Source"))
    data = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    pick = 'style="background:var(--surf2);color:var(--fg);border:1px solid var(--bd);border-radius:6px;padding:5px 8px;"'
    return "".join([
        '<div class="section"><h2 style="margin-bottom:8px;">Every run, by model family</h2>',
        '<div class="sub" style="margin-bottom:10px;">Pick a model to see each way it was run, on every engine and '
        "machine, with frontier models on the same tests in blue. <b>Better</b> or <b>Worse</b> means the questions gained "
        "and lost are unlikely to be chance (sign test, 5%). Small tests and single runs prove little, and MMLU-Pro here "
        "is a fixed sample of short questions. Score × tok/s is the score percent times measured tok/s. "
        "Click a column to sort. A 32-question screen reaches math-01 through math-08. Choice-Point was dropped "
        "on 2026-12-23: no gain beyond noise.</div>",
        f'<div class="row" style="margin-bottom:10px;"><label>Model <select id="x-family" {pick}><option value="">All models'
        f'</option></select></label><label>Kind <select id="x-kind" {pick}><option value="">All kinds</option></select>'
        f'</label><label>5-min screen <select id="x-screen" {pick}><option value="hide">hide failed (not yet '
        'screened stays)</option><option value="all">include failed</option><option value="only">passed only</option>'
        '</select></label>'
        '<label><input type="checkbox" id="x-cloud" checked> show frontier models on the same tests</label>'
        '<span class="sub" id="x-count"></span></div>',
        f'<div class="tbl-wrap" style="max-height:640px;overflow:auto;"><table><thead><tr>{head}</tr></thead>'
        '<tbody id="x-body"></tbody></table></div></div>',
        f'<script type="application/json" id="explore-data">{data}</script>', EXPLORE_JS,
    ])


DOWNLOADS = (
    '<div class="section"><h2 style="margin-bottom:8px;">Download the dataset</h2>'
    '<div class="sub">Every published result, local and frontier, with its source file and timestamps: '
    '<a href="data/results.json" download>results.json</a> &middot; <a href="data/results.csv" download>results.csv</a>'
    ' &middot; <a href="data/hard_gauntlet_questions.txt">Hard Gauntlet questions</a> &middot; '
    '<a href="https://github.com/matthewhale/RadiSalt-MMAScout/blob/main/benchmarks/TESTING_GUIDE.md">how to add yours</a>'
    '</div></div>')


def build_html(data: dict) -> str:
    data_json = json.dumps(data, ensure_ascii=False)
    ab_html = DOWNLOADS + explore_section(data.get("explore") or []) + math_section()
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>MMAScout · Live Benchmark Shootout & Frontier Dashboard</title>
<style>
  :root {{
    --bg: #0c1118; --surf: #131a24; --surf2: #192230; --bd: #263244;
    --fg: #e6edf5; --muted: #93a4bc; --dim: #6c7f99;
    --acc: #4f9cf9; --ok: #3fb950; --warn: #d29922; --bad: #f85149; --info: #58a6ff;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif; background: var(--bg); color: var(--fg); line-height: 1.45; }}
  .wrap {{ max-width: 1320px; margin: 0 auto; padding: 28px 20px 64px; }}
  h1 {{ font-size: 24px; margin: 0 0 6px; font-weight: 700; letter-spacing: -0.02em; }}
  h2 {{ font-size: 17px; margin: 0; font-weight: 600; }}
  .sub {{ color: var(--muted); font-size: 13px; }}
  .row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }}
  .spacer {{ flex: 1; }}
  .pill {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; border: 1px solid var(--bd); background: var(--surf); color: var(--muted); }}
  .pill.acc {{ border-color: #2f5a94; color: var(--acc); background: #132238; }}
  .pill.ok {{ border-color: #265934; color: var(--ok); background: #102418; }}
  .grid4 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin: 20px 0; }}
  .grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 14px; margin: 18px 0; }}
  .card {{ background: var(--surf); border: 1px solid var(--bd); border-radius: 10px; padding: 16px; }}
  .stat-lbl {{ font-size: 12px; color: var(--muted); margin-bottom: 4px; }}
  .stat-val {{ font-size: 22px; font-weight: 700; }}
  .stat-delta {{ font-size: 12px; color: var(--ok); margin-top: 3px; }}
  .stat-delta.info {{ color: var(--info); }}
  .btn {{ background: var(--surf); color: var(--muted); border: 1px solid var(--bd); border-radius: 7px; padding: 6px 12px; font-size: 12.5px; cursor: pointer; font-weight: 500; }}
  .btn:hover {{ border-color: var(--acc); color: var(--fg); }}
  .btn.active {{ background: #1b3150; border-color: var(--acc); color: #fff; }}
  .section {{ margin-top: 28px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 10px; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--bd); text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 12px; background: var(--surf2); position: sticky; top: 0; cursor: pointer; user-select: none; }}
  th.num, td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  tr:hover td {{ background: #17202e; }}
  tr.tone-ok td:first-child {{ border-left: 3px solid var(--ok); }}
  tr.tone-info td:first-child {{ border-left: 3px solid var(--info); }}
  tr.tone-bad td:first-child {{ border-left: 3px solid var(--bad); }}
  .tbl-wrap {{ overflow-x: auto; border: 1px solid var(--bd); border-radius: 10px; background: var(--surf); }}
  .bar-row {{ display: grid; grid-template-columns: 150px 1fr 70px; align-items: center; gap: 10px; margin: 7px 0; font-size: 12.5px; }}
  .bar-track {{ height: 14px; background: #0e141d; border: 1px solid var(--bd); border-radius: 4px; overflow: hidden; display: flex; gap: 2px; }}
  .bar-fill {{ height: 100%; border-radius: 3px; }}
  .q-badge {{ display: inline-block; padding: 2px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; margin-right: 3px; }}
  .q-pass {{ background: #12291a; color: var(--ok); border: 1px solid #235332; }}
  .q-fail {{ background: #2c1416; color: var(--bad); border: 1px solid #5c2428; }}
  .timeline {{ border-left: 2px solid var(--bd); margin-top: 12px; padding-left: 16px; }}
  .tl-item {{ margin-bottom: 14px; position: relative; }}
  .tl-item::before {{ content: ""; width: 8px; height: 8px; border-radius: 50%; background: var(--acc); position: absolute; left: -21px; top: 5px; }}
  .tl-ts {{ font-size: 11.5px; color: var(--dim); font-variant-numeric: tabular-nums; }}
  .tl-title {{ font-size: 13.5px; font-weight: 600; margin: 2px 0; }}
  .tl-det {{ font-size: 12.5px; color: var(--muted); }}
  a {{ color: var(--acc); text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="row">
    <h1>MMAScout · Benchmark Shootout &amp; Frontier Comparison</h1>
    <span class="pill acc">Auto-Published via GitHub Pages</span>
    <span class="pill ok" id="updated-pill"></span>
    <span class="spacer"></span>
    <a class="pill acc" href="https://paypal.me/flopster" target="_blank" rel="noopener noreferrer">Help Me Test More Hardware</a>
    <a class="pill" href="https://github.com/matthewhale/RadiSalt-MMAScout" target="_blank">GitHub Repo</a>
    <a class="pill" href="https://huggingface.co/FlopSterStudios/RadiSalt-MMAScout" target="_blank">Hugging Face Hub</a>
  </div>
  <div class="sub" style="margin-top:6px;">
    Local consumer hardware (RTX 5060 Ti 16 GB + 64 GB RAM, and AMD Strix Halo 128 GB unified, and GTX 1080 Ti 11 GB; $0/M tokens) vs. Mainstream Frontier APIs (Anthropic Claude 5.6, OpenAI GPT-6.3 Astra / o3, SpaceX Grok 5, xAI Grok 4.7).
  </div>

  <div class="grid4">
    <div class="card"><div class="stat-lbl">Latest: Mistral-5 IQ2_XS+2L</div><div class="stat-val">95 / 204 t/s</div><div class="stat-delta">1-slot / 4-slot · 845 t/s MMQ prefill</div></div>
    <div class="card"><div class="stat-lbl">SimpleQA Non-Hallucination</div><div class="stat-val">86.0%</div><div class="stat-delta">SimpleQA-100: 1 right, 14 wrong, 85 declined</div></div>
    <div class="card"><div class="stat-lbl">Peak 1-Slot / 4-Slot Decode</div><div class="stat-val">136.6 / 250.1 t/s</div><div class="stat-delta info">Qwen4-35B NVFP4 + 2L MXFP8 (98% GSM/HE)</div></div>
    <div class="card"><div class="stat-lbl">Live Hard Gauntlet (8 Hard Qs)</div><div class="stat-val" id="gauntlet-kpi">—</div><div class="stat-delta info" id="gauntlet-sub">Head-to-head deterministic Python grader</div></div>
  </div>

  <div class="section">
    <div class="row" style="margin-bottom:10px;">
      <h2>Mainstream Frontier vs. Local MMAScout</h2>
      <div class="spacer"></div>
      <button class="btn active" id="btn-gauntlet" onclick="setFrontierMode('gauntlet')">Live Hard Gauntlet (Head-to-Head)</button>
      <button class="btn" id="btn-same" onclick="setFrontierMode('same')">Same Tests (Head-to-Head)</button>
      <button class="btn" id="btn-cards" onclick="setFrontierMode('cards')">Published Scores (with sources)</button>
    </div>
    <div id="frontier-container"></div>
  </div>

  <div class="section">
    <div class="row" style="margin-bottom:8px;">
      <h2>Local Bookend Shootout (Sortable)</h2>
      <div class="spacer"></div>
      <div class="row" id="family-filters"></div>
    </div>
    <div class="row" style="margin-bottom:8px;">
      <span class="sub" style="font-weight:600;">Card / Memory:</span>
      <div class="row" id="hw-filters"></div>
    </div>
    <div class="tbl-wrap"><table id="bench-table"></table></div>
    <div class="grid2">
      <div class="card"><h2 style="margin-bottom:8px;">Throughput: 1-Slot vs 4-Slot Aggregate (tok/s)</h2><div id="chart-speed"></div></div>
      <div class="card"><h2 style="margin-bottom:8px;">Accuracy: GSM8K-50 vs HumanEval-50 (%)</h2><div id="chart-acc"></div></div>
    </div>
  </div>

  {ab_html}

  <div class="section">
    <div class="row" style="margin-bottom:10px;">
      <h2>Real-World Cost &amp; Power Calculator (Local Wall kWh vs. Cloud API + Idle PC)</h2>
      <span class="spacer"></span>
      <span class="sub">Measured live: RTX 5060 Ti 153 W GPU (~250 W wall) · Idle PC ~75 W while cloud API runs</span>
    </div>
    <div class="card">
      <div class="row" style="gap:14px;margin-bottom:12px;">
        <label class="sub">Electricity ($/kWh): <input id="c-kwh" type="number" step="0.01" min="0.01" value="0.34" oninput="renderCost()" style="width:76px;background:var(--bg);color:var(--fg);border:1px solid var(--bd);border-radius:6px;padding:4px 7px;margin-left:4px;" /></label>
        <label class="sub">Output (M tok): <input id="c-out" type="number" step="0.1" min="0.1" value="1.0" oninput="renderCost()" style="width:72px;background:var(--bg);color:var(--fg);border:1px solid var(--bd);border-radius:6px;padding:4px 7px;margin-left:4px;" /></label>
        <label class="sub">Input (M tok, 75% cached): <input id="c-in" type="number" step="0.1" min="0" value="1.0" oninput="renderCost()" style="width:72px;background:var(--bg);color:var(--fg);border:1px solid var(--bd);border-radius:6px;padding:4px 7px;margin-left:4px;" /></label>
        <label class="sub">Local Wall (W): <input id="c-locw" type="number" step="5" min="30" value="250" oninput="renderCost()" style="width:72px;background:var(--bg);color:var(--fg);border:1px solid var(--bd);border-radius:6px;padding:4px 7px;margin-left:4px;" /></label>
        <label class="sub">Cloud Idle PC (W): <input id="c-idlew" type="number" step="5" min="0" value="75" oninput="renderCost()" style="width:72px;background:var(--bg);color:var(--fg);border:1px solid var(--bd);border-radius:6px;padding:4px 7px;margin-left:4px;" /></label>
        <button class="btn" onclick="document.getElementById('c-out').value='0.32';document.getElementById('c-in').value='0.30';renderCost()">TB 2.0 (Current)</button>
        <button class="btn" onclick="document.getElementById('c-out').value='1.0';document.getElementById('c-in').value='1.0';renderCost()">1M Out</button>
        <button class="btn" onclick="document.getElementById('c-out').value='10.0';document.getElementById('c-in').value='10.0';renderCost()">10M Out</button>
      </div>
      <div class="tbl-wrap"><table id="cost-table"></table></div>
    </div>
  </div>

  <div class="section">
    <h2 style="margin-bottom:8px;">4-System Distributed Test &amp; Bookend Matrix</h2>
    <div class="tbl-wrap"><table id="hw-table"></table></div>
  </div>

  <div class="section">
    <h2 style="margin-bottom:8px;">Hugging Face Model Hub Status</h2>
    <div class="tbl-wrap"><table id="hf-table"></table></div>
  </div>

  <div class="section">
    <div class="row">
      <h2>Timestamped Run &amp; Milestone History</h2>
      <span class="spacer"></span>
      <span class="sub">Auto-updated whenever benchmarks are run &amp; published</span>
    </div>
    <div class="card" style="margin-top:10px;"><div class="timeline" id="history-tl"></div></div>
  </div>
</div>

<script>
const DATA = {data_json};
document.getElementById("updated-pill").textContent = "Updated " + DATA.generated_utc.replace("T", " ").slice(0, 16) + " UTC";

let frontierMode = "gauntlet";
let sameTest = 0;
if (!(DATA.same || []).length) document.getElementById("btn-same").style.display = "none";
let curFamily = "latest";
let curHw = "all";
let sortKey = "order";
let sortAsc = true;

function esc(s) {{ return String(s ?? "").replace(/[&<>"]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[c])); }}

function renderFrontier() {{
  document.getElementById("btn-gauntlet").classList.toggle("active", frontierMode === "gauntlet");
  document.getElementById("btn-same").classList.toggle("active", frontierMode === "same");
  document.getElementById("btn-cards").classList.toggle("active", frontierMode === "cards");
  const el = document.getElementById("frontier-container");
  const g = DATA.gauntlet;
  if (g && g.results && g.results.length) {{
    const top = Math.max(...g.results.map(r => r.passed));
    const loc = g.results.find(r => r.provider.includes("Local"));
    document.getElementById("gauntlet-kpi").textContent = loc ? `${{loc.passed}}/8 Local vs ${{top}}/8 Frontier` : `${{top}}/8 Top Frontier`;
    document.getElementById("gauntlet-sub").textContent = `Measured ${{g.timestamp_utc.slice(0,16).replace("T"," ")}} UTC`;
  }}

  if (frontierMode === "gauntlet") {{
    const rows = g.results || [];
    let html = `<div class="sub" style="margin-bottom:8px;">${{esc(g.benchmark)}} · Timestamp: ${{esc(g.timestamp_utc)}} · Identical 1-shot prompt, zero tools, deterministic Python grader. Local rows are graded on the first complete answer object; a run cut off before giving one is unscored. Cloud rows are one attempt each; local rows marked "middle of attempts" had three. Local rows show one setup per model and machine: the highest score, then the one backed by repeat attempts, then the newest run. Every other run is listed under Every run, by model family. With eight questions, a one-point gap does not show that one model is better.</div>`;
    html += `<div class="tbl-wrap"><table><thead><tr><th>Model</th><th>Provider</th><th class="num">Score</th><th class="num">Pass %</th><th>Per-Question Breakdown (Q1–Q8)</th></tr></thead><tbody>`;
    for (const r of rows) {{
      const cls = r.provider.includes("Local") ? "tone-ok" : (r.passed === 8 ? "tone-info" : "");
      let qs = "";
      for (let i = 1; i <= 8; i++) {{
        const c = (r.checks || {{}})[`q${{i}}`];
        // a question with no recorded result is grey, never shown as failed
        const look = c ? `q-badge ${{c.pass ? 'q-pass' : 'q-fail'}}"` : 'q-badge" style="opacity:.4"';
        qs += `<span class="${{look}} title="${{esc(c ? c.detail || '' : 'not recorded')}}">Q${{i}}</span>`;
      }}
      html += `<tr class="${{cls}}"><td>${{esc(r.model)}}</td><td>${{esc(r.provider)}}${{r.detail ? `<div class="sub">${{esc(r.detail)}}</div>` : ""}}</td><td class="num"><b>${{r.passed}}/${{r.total}}</b></td><td class="num">${{r.pct.toFixed(1)}}%</td><td>${{qs}}</td></tr>`;
    }}
    html += `</tbody></table></div>`;
    el.innerHTML = html;
  }} else if (frontierMode === "same") {{
    const tests = DATA.same || [];
    const t = tests[sameTest] || tests[0];
    let html = `<div class="sub" style="margin-bottom:8px;">${{esc(DATA.sameNote || "")}}</div><div class="row">`;
    tests.forEach((x, i) => {{ html += `<button class="btn ${{x === t ? "active" : ""}}" onclick="sameTest=${{i}};renderFrontier()">${{esc(x.suite)}}</button>`; }});
    html += `</div><div class="tbl-wrap" style="max-height:640px;overflow:auto;"><table><thead><tr><th class="num">#</th><th>Model</th><th>Pack</th><th>What was run</th><th>Effort</th><th class="num">Right</th><th class="num">Score</th><th>Against ${{esc(t.reference || "reference")}}</th><th>Engine / provider</th><th>Hardware</th></tr></thead><tbody>`;
    t.rows.forEach((r, i) => {{
      const rank = t.rows.findIndex(o => o.pct === r.pct) + 1;
      html += `<tr class="${{r.frontier ? "tone-info" : "tone-ok"}}"><td class="num">${{r.done ? rank : ""}}</td><td>${{esc(r.model)}}</td><td>${{esc(r.pack)}}${{r.gib ? `<div class="sub">${{Number(r.gib).toFixed(1)}} GiB</div>` : ""}}</td><td>${{esc(r.what)}}</td><td>${{esc(r.effort)}}</td><td class="num">${{esc(r.right)}}</td><td class="num"><b>${{r.done ? r.pct.toFixed(1) + "%" : ""}}</b></td><td>${{esc(r.versus)}}</td><td>${{esc(r.engine)}}</td><td>${{esc(r.machine)}}</td></tr>`;
    }});
    el.innerHTML = html + `</tbody></table></div>`;
  }} else {{
    let html = `<div class="sub" style="margin-bottom:8px;">Scores published by others, each linked to the page it was read from. They were not measured here. A test or question set with a different name is a different test, so do not set them against our small samples.</div>`;
    html += `<div class="tbl-wrap" style="max-height:640px;overflow:auto;"><table><thead><tr><th>Model</th><th>Test</th><th class="num">Score</th><th>Published by</th><th>Source</th></tr></thead><tbody>`;
    for (const r of [...DATA.published].sort((a, b) => a.s.localeCompare(b.s) || b.p - a.p)) {{
      html += `<tr><td>${{esc(r.m)}}</td><td>${{esc(r.s)}}</td><td class="num">${{esc(r.sc)}}</td><td>${{esc(r.w.replace('published by ', ''))}}</td><td><a href="${{esc(r.u)}}">${{esc(new URL(r.u).hostname)}}</a></td></tr>`;
    }}
    html += `</tbody></table></div>`;
    el.innerHTML = html;
  }}
}}

function setFrontierMode(m) {{ frontierMode = m; renderFrontier(); }}

function renderBench() {{
  const fams = [["latest","Latest Tested"],["all","All Models"],["nemochonk","Mistral-5"],["qwen4-35b","Qwen4-35B"],["qfn","QFN"],["deepseek","DeepSeek-V4.1"]];
  document.getElementById("family-filters").innerHTML = fams.map(([k, lbl]) =>
    `<button class="btn ${{curFamily===k?'active':''}}" onclick="curFamily='${{k}}';renderBench()">${{lbl}}</button>`
  ).join("");

  const hwMap = new Map([["all", "All Hardware"]]);
  for (const r of DATA.bench_rows) {{ if (r.hw) hwMap.set(r.hw, r.hwLabel || r.hw); }}
  document.getElementById("hw-filters").innerHTML = Array.from(hwMap.entries()).map(([k, lbl]) =>
    `<button class="btn ${{curHw===k?'active':''}}" onclick="curHw='${{k}}';renderBench()">${{esc(lbl)}}</button>`
  ).join("");

  let rows = DATA.bench_rows.filter(r =>
    (curFamily === "latest" ? r.latest : (curFamily === "all" ? true : r.family === curFamily)) &&
    (curHw === "all" ? true : r.hw === curHw)
  );
  rows.sort((a, b) => {{
    let va = a[sortKey], vb = b[sortKey];
    if (va == null) return 1; if (vb == null) return -1;
    const d = typeof va === "string" ? va.localeCompare(vb) : va - vb;
    return sortAsc ? d : -d;
  }});

  const cols = [["label","Model / Variant",false],["hwLabel","Card / Memory",false],["engine","Engine",false],["packGib","Pack (GiB)",true],["vramMib","Memory (MiB)",true],["tps1","1-Slot (t/s)",true],["tps4","4-Slot (t/s)",true],["watts","Package W",true],["gsm","GSM8K-50",true],["he","HumanEval-50",true],["heTok","Mean HE Tok",true]];
  let th = cols.map(([k, lbl, num]) => `<th class="${{num?'num':''}}" onclick="toggleSort('${{k}}')">${{lbl}}${{sortKey===k ? (sortAsc?' ▲':' ▼') : ''}}</th>`).join("");
  let tb = rows.map(r => `<tr class="${{r.tone ? 'tone-'+r.tone : ''}}">
    <td>${{esc(r.label)}}</td><td>${{esc(r.hwLabel || r.hw || '—')}}</td><td>${{esc(r.engine)}}</td><td class="num">${{r.packGib.toFixed(2)}}</td><td class="num">${{r.vramMib != null ? Math.round(r.vramMib) : '—'}}</td>
    <td class="num">${{r.tps1.toFixed(1)}}</td><td class="num">${{r.tps4 != null ? r.tps4.toFixed(1) : esc(r.tps4Note || '—')}}</td>
    <td class="num">${{r.watts != null ? r.watts.toFixed(0) : '—'}}</td><td class="num">${{r.gsm != null ? r.gsm.toFixed(1)+'%' : '—'}}</td><td class="num">${{r.he != null ? r.he.toFixed(1)+'%' : '—'}}</td><td class="num">${{r.heTok ?? '—'}}</td></tr>`).join("");
  document.getElementById("bench-table").innerHTML = `<thead><tr>${{th}}</tr></thead><tbody>${{tb}}</tbody>`;

  const maxTps = Math.max(100, ...rows.map(r => Math.max(r.tps1 || 0, r.tps4 || 0)));
  document.getElementById("chart-speed").innerHTML = rows.map(r => `
    <div class="bar-row"><div>${{esc(r.short)}}</div>
      <div class="bar-track">
        <div class="bar-fill" style="width:${{((r.tps1||0)/maxTps*100).toFixed(1)}}%;background:var(--info);" title="1-Slot: ${{r.tps1}} t/s"></div>
        <div class="bar-fill" style="width:${{(((r.tps4||0)-(r.tps1||0))>0 ? ((r.tps4-r.tps1)/maxTps*100) : 0).toFixed(1)}}%;background:var(--ok);opacity:.8;" title="4-Slot: ${{r.tps4 || 'N/A'}} t/s"></div>
      </div>
      <div class="num">${{r.tps1.toFixed(0)}} / ${{r.tps4 ? r.tps4.toFixed(0) : '—'}}</div>
    </div>`).join("");

  document.getElementById("chart-acc").innerHTML = rows.filter(r => r.gsm != null).map(r => `
    <div class="bar-row"><div>${{esc(r.short)}}</div>
      <div class="bar-track">
        <div class="bar-fill" style="width:${{r.gsm}}%;background:var(--info);" title="GSM8K: ${{r.gsm}}%"></div>
      </div>
      <div class="num">${{r.gsm.toFixed(0)}}% / ${{r.he.toFixed(0)}}%</div>
    </div>`).join("");
}}

function toggleSort(k) {{ if (sortKey === k) sortAsc = !sortAsc; else {{ sortKey = k; sortAsc = (k === "label" || k === "packGib" || k === "heTok"); }} renderBench(); }}

function renderStaticTables() {{
  const mkTbl = (id, headers, rows) => {{
    document.getElementById(id).innerHTML = `<thead><tr>${{headers.map(h=>`<th>${{esc(h)}}</th>`).join("")}}</tr></thead><tbody>${{rows.map(r=>`<tr>${{r.map(c=>`<td>${{esc(c)}}</td>`).join("")}}</tr>`).join("")}}</tbody>`;
  }};
  mkTbl("hw-table", ["GPU Target","Unified Engine","Download / Bookend Recipe","Context / KV","Speed / Path","Next Test & Iteration"], DATA.hw_matrix);
  mkTbl("hf-table", ["Model Pack","Size","Target Hardware","Upload Status"], DATA.hf_hub);

  document.getElementById("history-tl").innerHTML = DATA.history.map(h => `
    <div class="tl-item">
      <div class="tl-ts">${{esc(h.ts)}} · <span class="pill" style="padding:1px 7px;font-size:10.5px;">${{esc(h.tag)}}</span></div>
      <div class="tl-title">${{esc(h.title)}}</div>
      <div class="tl-det">${{esc(h.detail)}}</div>
    </div>`).join("");
}}

function renderCost() {{
  const rate = Math.max(0, parseFloat(document.getElementById("c-kwh").value) || 0.34);
  const outM = Math.max(0.01, parseFloat(document.getElementById("c-out").value) || 1.0);
  const inM = Math.max(0, parseFloat(document.getElementById("c-in").value) || 1.0);
  const locW = Math.max(10, parseFloat(document.getElementById("c-locw").value) || 250);
  const idleW = Math.max(0, parseFloat(document.getElementById("c-idlew").value) || 75);

  const models = [
    {{ name: "MMAScout · Mistral-5 IQ2_XS+2L (4-Slot)", type: "Local", watts: locW, tps: 154, inP: 0, cacheP: 0, outP: 0, tone: "ok" }},
    {{ name: "MMAScout · Mistral-5 IQ2_XS+2L (1-Slot)", type: "Local", watts: Math.round(locW * 0.92), tps: 95, inP: 0, cacheP: 0, outP: 0, tone: "ok" }},
    {{ name: "MMAScout · Qwen4-35B NVFP4+2L (4-Slot)", type: "Local", watts: locW, tps: 250, inP: 0, cacheP: 0, outP: 0, tone: "ok" }},
    {{ name: "AMD Strix Halo · Qwen4-35B RAD2 (4-Slot)", type: "Local", watts: 115, tps: 145, inP: 0, cacheP: 0, outP: 0, tone: "ok" }},
    {{ name: "Anthropic · Claude Opus 4.6 / 5.6", type: "Cloud API", watts: idleW, tps: 65, inP: 15.0, cacheP: 1.50, outP: 75.0, tone: "bad" }},
    {{ name: "Anthropic · Claude Sonnet 4.6 / 5.6", type: "Cloud API", watts: idleW, tps: 85, inP: 3.0, cacheP: 0.30, outP: 15.0, tone: "info" }},
    {{ name: "OpenAI · GPT-5.2 / 6.3 Astra", type: "Cloud API", watts: idleW, tps: 90, inP: 1.75, cacheP: 0.18, outP: 14.0, tone: "info" }},
    {{ name: "SpaceX · Grok 5 (standard price)", type: "Cloud API", watts: idleW, tps: 145, inP: 2.0, cacheP: 0.20, outP: 6.0, tone: "info" }},
    {{ name: "xAI · Grok 4 / 4.7", type: "Cloud API", watts: idleW, tps: 95, inP: 3.0, cacheP: 0.75, outP: 15.0, tone: "info" }},
  ];

  const baseLocal = ((outM * 1e6) / (154 * 3600)) * (locW / 1000) * rate;
  let tb = models.map(m => {{
    const hrs = (outM * 1e6) / (m.tps * 3600);
    const kwh = (m.watts / 1000) * hrs;
    const pwrCost = kwh * rate;
    const apiCost = (inM * 0.25 * m.inP) + (inM * 0.75 * m.cacheP) + (outM * m.outP);
    const total = pwrCost + apiCost;
    const mult = baseLocal > 0 ? total / baseLocal : 1;
    return `<tr class="${{m.tone ? 'tone-'+m.tone : ''}}">
      <td>${{esc(m.name)}}</td><td>${{m.type}}</td><td class="num">${{m.watts}} W</td><td class="num">${{hrs.toFixed(2)}} h</td>
      <td class="num">${{kwh.toFixed(3)}} kWh</td><td class="num">$${{pwrCost.toFixed(2)}}</td>
      <td class="num">$${{apiCost.toFixed(2)}}</td><td class="num"><b>$${{total.toFixed(2)}}</b></td>
      <td class="num">${{mult <= 1.05 ? '1.0x (Base)' : mult.toFixed(1) + 'x'}}</td></tr>`;
  }}).join("");
  document.getElementById("cost-table").innerHTML = `<thead><tr><th>Model / Runtime</th><th>Mode</th><th class="num">Avg Power</th><th class="num">Run Time</th><th class="num">Energy (kWh)</th><th class="num">Power Cost</th><th class="num">API Cost</th><th class="num">Total Cost</th><th class="num">vs Local 4-Slot</th></tr></thead><tbody>${{tb}}</tbody>`;
}}

renderFrontier();
renderBench();
renderCost();
renderStaticTables();
</script>
</body>
</html>
"""


def main() -> None:
    gauntlet = load_gauntlet()
    harbor = load_harbor_summary()
    history = list(BASE_HISTORY)
    for h in harbor:
        pass_str = f" · {h['passed']}/{h['completed']} PASSED ({h['mean']*100:.0f}%)" if h.get("mean") is not None and h.get("completed") else ""
        history.insert(0, {
            "ts": (h.get("updated") or h.get("started") or "")[:16].replace("T", " ") + " UTC",
            "tag": "HARBOR",
            "title": f"Terminal-Bench 2.0 · {h['job']}{pass_str}",
            "detail": f"Completed {h['completed']}/{h['total']} trials ({h['running']} running, {h['errors']} errors).",
        })

    pascal = load_pascal()
    if pascal.get("tps1"):
        score = next((f", Hard Gauntlet {a['passed']}/8" for a in pascal.get("gauntlet", []) if a.get("passed") is not None), "")
        history.insert(0, {"ts": pascal["measured_utc"][:16].replace("T", " ") + " UTC", "tag": "BENCH",
                           "title": f"GTX 1080 Ti: {pascal['model']} at {pascal['tps1']:.1f} tok/s{score}",
                           "detail": f"{pascal['engine']}, {pascal['settings']}."})

    ingests = load_ingests()
    explore = explore_rows(build_dataset.build())
    strix = next((d for d in ingests if d.get("hw") == "strix-halo-128g"), {})
    data = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "bench_rows": BENCH_ROWS + ingest_bench_rows(ingests) + pascal_bench_rows(pascal),
        "published": [r for r in explore if r["k"] == "published"],
        "gauntlet": gauntlet_with_local(gauntlet, ingests, pascal),
        "same": frontier_compare.tables(),
        "sameNote": " ".join([frontier_compare.NOTE] + [f"{r['model']}: {r['note']}" for r in frontier_compare.references()]),
        "harbor": harbor,
        "hw_matrix": HW_MATRIX,
        "hf_hub": HF_HUB,
        "history": history,
        "explore": explore,
    }
    DOCS_OUT.parent.mkdir(parents=True, exist_ok=True)
    DOCS_OUT.write_text(build_html(data), encoding="utf-8")
    (RESULTS_DIR / "dashboard_data.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    idea_log.write()
    print(f"Published dashboard -> {DOCS_OUT} ({DOCS_OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
