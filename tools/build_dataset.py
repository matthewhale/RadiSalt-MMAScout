"""The running dataset: every published result, local and frontier, in docs/data/results.json and results.csv.

Records are never dropped. A changed record keeps its earlier values under "history", and one that has left its source
file is marked in_current_source=false.
"""
import ast
import csv
import datetime
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"
OUT = ROOT / "docs" / "data"

# one column per field of the CSV; the JSON also has per_item, checks and history
COLUMNS = ["record_id", "family", "kind", "measured", "first_published", "updated", "in_current_source", "source_file",
           "result_file", "machine", "engine", "provider", "model", "pack", "pack_gib", "stage", "type", "suite",
           "change", "baseline_id", "effort", "thinking", "temperature", "max_tokens", "context", "settings",
           "passed", "n", "score_pct", "attempts", "tokens", "seconds", "tok_s", "tps1", "tps4", "prefill_tps",
           "load_s", "vram_mib", "ram_mib", "watts", "status", "note", "baseline_score_pct", "diff_pts", "gained", "lost",
           "result"]
FRONTIER_NOTE = ("One attempt, no tools, collected through coding-agent subagents; which model served each run was not "
                 "independently confirmed.")


def record(kind: str, path: Path, ident: str, **fields) -> dict:
    source = path.relative_to(ROOT).as_posix()
    return {"record_id": f"{kind}:{path.name}:{ident}", "kind": kind, "source_file": source,
            **{k: v for k, v in fields.items() if v not in (None, "", [], {})}}


def from_testing_files() -> list[dict]:
    out = []
    for path in sorted(RESULTS.glob("*_TESTING_DATA.md")):
        block = re.search(r"```json\s*(\{.*?\})\s*```", path.read_text(encoding="utf-8"), re.S)
        try:
            data = json.loads(block.group(1))
        except (AttributeError, json.JSONDecodeError):
            continue
        common = {"machine": data.get("hwLabel") or data.get("hw")}
        engine = f"{data.get('engine', '')} {data.get('engine_version', '')}".strip()
        for section, kind in (("throughput", "speed"), ("gauntlet", "gauntlet"), ("tests", "test")):
            for n, r in enumerate(data.get(section, [])):
                if not r.get("publish") or (kind != "speed" and r.get("thinking") == "off"):
                    continue
                fields = {k: v for k, v in r.items() if k not in ("id", "publish", "source")}
                if kind == "gauntlet":
                    fields.update(n=fields.pop("total", None), tokens=fields.pop("completion_tokens", None),
                                  score_pct=fields.pop("pct", None), suite="Hard Gauntlet (8 questions)")
                if kind == "speed":
                    fields["model"] = fields.pop("label", None)
                fields["engine"] = fields.get("engine") or engine
                if fields.get("baseline_id"):
                    fields["baseline_id"] = f"test:{path.name}:{fields['baseline_id']}"
                out.append(record(kind, path, r.get("id") or str(n), result_file=r.get("source"), **common, **fields))
    return out


def from_gauntlet_files() -> list[dict]:
    out = []
    path = RESULTS / "local_gauntlet_5060ti.json"
    if path.exists():
        for r in json.loads(path.read_text(encoding="utf-8"))["results"]:
            ident = re.sub(r" \(5060 Ti.*", "", r["model"])
            out.append(record("gauntlet", path, ident, suite="Hard Gauntlet (8 questions)",
                              machine="RTX 5060 Ti 16G + 64G RAM", model=r["model"], provider=r["provider"],
                              engine=r.get("engine"), measured=r.get("measured"), pack_gib=r.get("pack_gib"),
                              attempts=r.get("attempts"), effort="high", thinking="on", temperature=0.6,
                              max_tokens=48000, passed=r["passed"], n=r["total"], score_pct=r["pct"],
                              seconds=r.get("elapsed_s"), checks=r.get("checks")))
    path = RESULTS / "frontier_hard_gauntlet.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        for r in data["results"]:
            cloud = not r["provider"].startswith("Local")
            out.append(record("gauntlet", path, r["model"], suite="Hard Gauntlet (8 questions)", model=r["model"],
                              provider=r["provider"], machine="provider cloud" if cloud else None,
                              measured=str(data.get("timestamp_utc", ""))[:10], passed=r["passed"], n=r["total"],
                              score_pct=r["pct"], seconds=r.get("elapsed_s"), checks=r.get("checks"),
                              note=FRONTIER_NOTE if cloud else None))
    return out


FAMILIES = [("flash-next", "Qwen4 Flash-Next"), ("flash next", "Qwen4 Flash-Next"), ("qfn", "Qwen4 Flash-Next"),
            ("qwen4", "Qwen4-35B-A3B"), ("inkling", "Inkling-2-Mini"), ("mistral-5", "Mistral-5-Nano"),
            ("nemochonk", "Mistral-5-Nano"), ("deepseek", "DeepSeek V4.1 Flash"), ("ornith", "Ornith-1.0-9B"),
            ("coder", "Qwen2.5-Coder"), ("muse", "Muse-Glimmer"), ("rocket", "Qwen4-35B-A3B"), ("iq4", "Qwen4-35B-A3B"),
            ("udiq1s", "Qwen4-35B-A3B"), ("ud-iq1_s", "Qwen4-35B-A3B"), ("claude opus", "Claude Opus"),
            ("claude sonnet", "Claude Sonnet"), ("gpt", "GPT"), ("grok", "Grok"), ("gemini", "Gemini")]


def family(r: dict) -> str:
    """The model a record is about, whatever pack, engine or machine ran it."""
    for text in (r.get("model"), r.get("pack"), r.get("family"), r.get("record_id")):
        low = str(text or "").lower()
        for needle, name in FAMILIES:
            if needle in low:
                return name
    return "Other"


LOCAL = "RTX 5060 Ti 16G + 64G RAM"
SUITES = {"ifeval": "IFEval", "gsm8k50": "GSM8K", "gsm8k": "GSM8K", "humaneval50": "HumanEval",
          "humaneval": "HumanEval", "aime10": "AIME"}
# saved result file -> the file it is compared with: each pair differs in pack layers or base quant
COMPARE_WITH = {
    **{f"iq1s_bookend_{tag}.json": "iq1s_bookend_A_0L.json" for tag in ("A1_1L", "B_2L", "C_3L", "D_4L", "Base_IQ3")},
    "iq1s_bookend_Ref_NVFP4_MX8.json": "iq1s_bookend_Base_NVFP4.json",
    "iq1s_bookend_QFN_1L.json": "iq1s_bookend_QFN_0L.json", "iq1s_bookend_QFN_2L.json": "iq1s_bookend_QFN_0L.json",
    "NemoChonk_IQ1S_2L.json": "NemoChonk_IQ1S_0L.json", "NemoChonk_UD_IQ2XXS_2L.json": "NemoChonk_IQ1S_0L.json",
    "NemoChonk_UD_IQ2XXS_3L_Dense.json": "NemoChonk_UD_IQ2XXS_2L.json",
    "NemoChonk_Basalt_UD_IQ2XXS_2L.json": "NemoChonk_Basalt_MXFP4.json",
}


def from_saved_files() -> list[dict]:
    """Older sweeps and evaluations, read from the result files their scripts saved."""
    dates_path = RESULTS / "measured_dates.json"
    dates = json.loads(dates_path.read_text(encoding="utf-8")) if dates_path.exists() else {}
    out = []
    for name, measured in dates.items():
        path = RESULTS / name
        if not path.exists() or name.startswith("nemochonk_shootout"):
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        label = d.get("label") or d.get("model") or d.get("tag") or path.stem
        label = label.replace("\u00b7", "-")
        engine = d.get("engine") or ("llama.cpp CUDA" if re.match(r"NemoChonk_(IQ|UD)", name) else "MMAScout-Nvidia (CUDA)")
        model = label
        if name.startswith("iq1s_bookend_"):
            model = ("Qwen4 Flash-Next " if "_QFN_" in name else "Qwen4-35B-A3B ") + label
        common = dict(model=model, engine=engine, machine=LOCAL, measured=measured,
                      pack_gib=d.get("pack_gib") or d.get("size_gib"))
        speed = d.get("throughput") if isinstance(d.get("throughput"), dict) else {}
        tps1 = speed.get("one_slot_tps") or d.get("one_slot_steady_tg_tps")
        if tps1:
            out.append(record("speed", path, "speed", tps1=tps1, tps4=speed.get("four_slot_agg_tps"),
                              vram_mib=d.get("vram_mib"), load_s=d.get("load_s"), **common))
        kind_of_test = "precision" if name in COMPARE_WITH or name in COMPARE_WITH.values() else "quality"
        groups = {k: d[k] for k in SUITES if isinstance(d.get(k), dict)}
        if d.get("benchmark"):
            groups = {d["benchmark"]: d}
        if isinstance(d.get("summary"), dict):
            groups = d["summary"]
        for key, g in groups.items():
            total, passed = g.get("total"), g.get("passed")
            if not total or passed is None:
                continue
            items = g.get("items") or []
            bits = "".join("1" if i.get("ok") else "0" for i in items) if len(items) == total else None
            suite = key if d.get("benchmark") else f"{SUITES.get(key, 'IFEval + JSON' if key == 'ifeval_json' else key)} ({total})"
            base = COMPARE_WITH.get(name)
            out.append(record("test", path, key, type=kind_of_test, suite=suite, passed=passed, n=total,
                              score_pct=round(100 * passed / total, 1), per_item=bits,
                              change=label if base else "baseline" if name in COMPARE_WITH.values() else "single run",
                              baseline_id=f"test:{base}:{key}" if base else None, **common))
    return out


def sign_test(gained: int, lost: int) -> float:
    """Chance of a split at least this uneven if the change made no difference (two-sided)."""
    n = gained + lost
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(gained, lost) + 1)) / 2 ** n) if n else 1.0


def compare(records: list[dict]) -> None:
    """Differences from the baseline are worked out here, never typed in."""
    by_id = {r["record_id"]: r for r in records}
    for r in records:
        for key in ("baseline_score_pct", "diff_pts", "gained", "lost", "result"):
            r.pop(key, None)
        base = by_id.get(r.get("baseline_id"))
        if not base or base.get("n") != r.get("n"):
            continue
        r["result"] = "Not judged: no per-question results"
        if r.get("score_pct") is not None and base.get("score_pct") is not None:
            r["baseline_score_pct"] = base["score_pct"]
            r["diff_pts"] = round(r["score_pct"] - base["score_pct"], 1)
        a, b = base.get("per_item"), r.get("per_item")
        if a and b and len(a) == len(b):
            r["gained"] = sum(o == "0" and n == "1" for o, n in zip(a, b))
            r["lost"] = sum(o == "1" and n == "0" for o, n in zip(a, b))
            r["result"] = ("No clear difference" if sign_test(r["gained"], r["lost"]) >= 0.05
                           else "Better" if r["gained"] > r["lost"] else "Worse")


def merge(current: list[dict], previous: list[dict], now: str) -> list[dict]:
    old = {r["record_id"]: r for r in previous}
    out = []
    bookkeeping = ("first_published", "updated", "history", "in_current_source", "family",
                   "baseline_score_pct", "diff_pts", "gained", "lost", "result")
    strip = lambda r: {k: v for k, v in r.items() if k not in bookkeeping}
    for r in current:
        before = old.pop(r["record_id"], None)
        r = {**r, "first_published": before["first_published"] if before else now, "in_current_source": True}
        if before:
            history = before.get("history", [])
            if strip(before) != strip(r):
                history = history + [{"replaced": now, **strip(before)}]
                r["updated"] = now
            elif before.get("updated"):
                r["updated"] = before["updated"]
            if history:
                r["history"] = history
        out.append(r)
    out += [{**r, "in_current_source": False} for r in old.values()]
    return sorted(out, key=lambda r: (r["kind"], r.get("measured") or "", r["record_id"]))


def gauntlet_questions() -> str:
    """The exact prompt, read from the grader script without running it."""
    tree = ast.parse((ROOT / "benchmarks" / "run_frontier_gauntlet.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "PROMPT" for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit("PROMPT not found in run_frontier_gauntlet.py")


def build() -> list[dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "results.json"
    before = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    records = merge(from_testing_files() + from_gauntlet_files() + from_saved_files(), before.get("records", []), now)
    for r in records:
        r["family"] = family(r)
    compare(records)
    ids = [r["record_id"] for r in records]
    assert len(ids) == len(set(ids)), "two records share an id"
    updated = before.get("updated") if records == before.get("records") else now
    path.write_text(json.dumps({"updated": updated, "guide": "benchmarks/TESTING_GUIDE.md", "records": records},
                               indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    with (OUT / "results.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for r in records:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in r.items()})
    (OUT / "hard_gauntlet_questions.txt").write_text(gauntlet_questions(), encoding="utf-8", newline="\n")
    return records


if __name__ == "__main__":
    print(f"{len(build())} records in {OUT}")
