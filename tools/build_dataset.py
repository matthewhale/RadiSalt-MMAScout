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
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"
OUT = ROOT / "docs" / "data"
sys.path.insert(0, str(ROOT / "benchmarks"))
import pick_settings  # noqa: E402  the pass rule for the quick screen lives there

# one column per field of the CSV; the JSON also has per_item, checks and history
COLUMNS = ["record_id", "family", "kind", "measured", "first_published", "updated", "in_current_source", "source_file",
           "result_file", "machine", "engine", "provider", "model", "pack", "pack_gib", "stage", "type", "suite",
           "change", "baseline_id", "effort", "thinking", "temperature", "max_tokens", "context", "settings",
           "passed", "n", "score_pct", "attempts", "tokens", "seconds", "tok_s", "tps1", "tps4", "prefill_tps",
           "load_s", "vram_mib", "ram_mib", "watts", "status", "note", "baseline_score_pct", "diff_pts", "gained", "lost",
           "result", "screen", "screen_score", "ram_added_gib", "drive_read_gib", "benchmark",
           "publisher", "source_type", "published", "url", "engine_version",
           "engine_build", "origin", "knowledge", "math", "language", "score_x_tok"]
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
        for section, kind in (("throughput", "speed"), ("gauntlet", "gauntlet"), ("tests", "test"), ("aa", "test")):
            for n, r in enumerate(data.get(section, [])):
                if not r.get("publish") or (kind != "speed" and r.get("thinking") == "off"):
                    continue
                fields = {k: v for k, v in r.items() if k not in ("id", "publish", "source")}
                if section == "aa":   # names its pack only by the id of a throughput row
                    pack = max((s for s in data.get("throughput", []) if r.get("id", "").startswith(s.get("id") or "?")),
                               key=lambda s: len(s["id"]), default={})
                    fields.update(model=pack.get("label"), score_pct=fields.pop("pct", None),
                                  suite=f"{r.get('suite')} ({r.get('n')})")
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


FAMILIES = [("flash-next", "Qwen3.8-Flash-Next"), ("flash next", "Qwen3.8-Flash-Next"), ("qfn", "Qwen3.8-Flash-Next"),
            ("qwen4", "Qwen4-35B-A3B"), ("inkling", "Inkling-2-Mini"), ("mistral-5", "Mistral-5-Nano"),
            ("mistral 5", "Mistral-5-Nano"),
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
            model = ("Qwen3.8-Flash-Next " if "_QFN_" in name else "Qwen4-35B-A3B ") + label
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


def kind_fields(run: dict) -> dict:
    """Knowledge, math and language counts, plus score percent times tok/s."""
    by = run.get("by_kind") or {}
    if not by:
        counts = {}
        for item in run.get("items") or []:
            kind = item.get("kind")
            if kind:
                hit, total = counts.get(kind, (0, 0))
                counts[kind] = (hit + int(bool(item.get("ok"))), total + 1)
        by = {kind: f"{hit}/{total}" for kind, (hit, total) in counts.items()}
    fields = {kind: by[kind] for kind in ("knowledge", "math", "language") if by.get(kind)}
    if run.get("tok_s") and run.get("n"):
        fields["score_x_tok"] = round(100 * run["right"] / run["n"] * run["tok_s"] / 100, 1)
    return fields


def from_quick_screens() -> list[dict]:
    out = []
    for path in sorted((RESULTS / "quick_screen").glob("*/*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        if not d.get("runs"):
            continue  # other experiments kept in the same folder
        res = d.get("resources", {})
        reference, tries = pick_settings.reference_index(d["runs"]), {}
        for index, run in enumerate(d["runs"]):
            if run.get("right") is None or not run.get("n"):
                continue  # a failed start is not a score
            ident = f"{run['effort']}-t{run['temperature']:g}"
            tries[ident] = tries.get(ident, 0) + 1
            if tries[ident] > 1:
                ident = f"{ident}-run{tries[ident]}"
            first = d["runs"][0]
            base = None
            if d.get("baseline"):
                other = path.with_name(d["baseline"] + ".json")
                if other.exists():
                    b = json.loads(other.read_text(encoding="utf-8"))["runs"][0]
                    base = f"screen:{other.name}:{b['effort']}-t{b['temperature']:g}"
            elif index:
                base = f"screen:{path.name}:{first['effort']}-t{first['temperature']:g}"
            setting = f"effort {run['effort']}, temperature {run['temperature']:g}"
            out.append(record(
                "screen", path, ident, suite=f"Quick screen v1 ({run['n']})", type="quick screen",
                label=d["label"], reference=index == reference and not d.get("method"), model=f"{d['model']} {d.get('pack', '')}".strip(), pack=d.get("pack"),
                engine_version=d.get("engine_version"), origin=d.get("origin"),
                pack_gib=d.get("pack_gib"), engine=d.get("engine"), machine=d.get("hw") or d.get("machine"),
                change=f"{d['method']}, {setting}" if d.get("method") else setting, baseline_id=base,
                effort=run["effort"], temperature=run["temperature"], seeds=[run["seed"]],
                thinking="on" if run.get("thought_on") else "off", passed=run["right"], n=run["n"],
                score_pct=round(100 * run["right"] / run["n"], 1), tok_s=run.get("tok_s"), tokens=run.get("tokens"),
                seconds=run.get("seconds"), per_item="".join("1" if i["ok"] else "0" for i in run["items"]),
                **kind_fields(run),
                vram_mib=res.get("vram_peak_mib"), ram_added_gib=res.get("ram_added_gib"),
                drive_read_gib=run.get("drive_read_gib", None if index else res.get("run_drive_read_gib")), load_s=res.get("load_s"),
                status="partial" if run.get("errors") else "complete",
                note=d.get("note") or None, measured=run["measured"]))  # local date and time
    return out


def from_techniques() -> list[dict]:
    """Finished loop, recheck and helper runs: one record per level, each compared with the run's first level."""
    out = []
    for path in sorted((RESULTS / "techniques").glob("*/*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("status") != "finished" or not d.get("summary") or d.get("errors"):
            continue
        s, base = d.get("settings") or {}, d["technique"] == "baseline"
        full = d["test"] == "quick_probe_v1"
        suite = f"Quick screen v1 ({d['n']})" if full else d["test"].replace("quick_probe_v1", "Quick screen v1")
        first = f"test:{path.name}:{d['summary'][0]['level']}"
        for i, lv in enumerate(d["summary"]):
            items = [{"kind": it.get("kind"), "ok": bool(v["ok"])} for it in d["items"] for v in it["levels"]
                     if v["level"] == lv["level"]]
            bits = "".join("1" if it["ok"] else "0" for it in items)
            if len(bits) != lv["n"] or bits.count("1") != lv["right"]:
                continue
            by = kind_fields({"items": items, "tok_s": lv.get("tok_s"), "n": lv["n"], "right": lv["right"]})
            out.append(record(
                "test", path, lv["level"], suite=suite, type="technique", model=f"{d['model']} {d['pack']}",
                pack=d["pack"], pack_gib=d.get("pack_gib"), engine=d.get("engine"),
                engine_version=d.get("engine_version"), machine=d.get("hw"),
                change=f"baseline, {lv['level']}" if base else f"{d['what']}: {lv['level']}",
                baseline_id=first if i and not base else None, effort=s.get("effort"), thinking="on",
                temperature=s.get("temperature"), max_tokens=s.get("max_tokens"), context=s.get("context"),
                passed=lv["right"], n=lv["n"], score_pct=round(100 * lv["right"] / lv["n"], 1), per_item=bits,
                tokens=lv.get("tokens"), seconds=lv.get("seconds"), tok_s=lv.get("tok_s"), status="complete",
                note=" ".join(x for x in (d.get("note"), d.get("detail")) if x), measured=d.get("measured"), **by))
    return out


def from_references() -> list[dict]:
    """Frontier models that answered our own question sets. Only finished tests are published."""
    out = []
    probe = json.loads((ROOT / "benchmarks" / "question_sets" / "quick_probe_v1.json").read_text(encoding="utf-8"))
    kinds = {i["id"]: i["kind"] for i in probe["items"]}
    for path in sorted(RESULTS.glob("*_reference.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("thinking") != "on":
            continue
        common = dict(model=d["model"], provider=d["provider"], machine="provider cloud", measured=d["measured"],
                      effort=d.get("effort"), thinking="on", note=d.get("note"))
        g = d.get("gauntlet")
        if g:
            out.append(record("gauntlet", path, d["model"], suite="Hard Gauntlet (8 questions)", passed=g["passed"],
                              n=g["total"], score_pct=g["pct"], checks=g.get("checks"), **common))
        for t in d.get("tests", []):
            if t.get("status") != "complete":
                continue
            screen = t["suite"].startswith("Quick screen")
            by = kind_fields({"items": [{"kind": kinds.get(i), "ok": b == "1"}
                                        for i, b in zip(t["ids"], t["per_item"])]}) if screen else {}
            out.append(record("screen" if screen else "test", path, t["key"], suite=t["suite"],
                              type="quick screen" if screen else "quality", change="one attempt, no tools",
                              passed=t.get("passed"), n=t["n"], score_pct=t["score_pct"], per_item=t.get("per_item"),
                              status="complete", **by, **common))
    return out


def from_published() -> list[dict]:
    """Scores other people published, each with the page it was read from. Kept apart from measured results."""
    path = RESULTS / "published_scores.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    out, seen = [], {}
    for r in data["results"]:
        ident = "|".join(str(r.get(k) or "") for k in ("model", "benchmark", "variant", "publisher", "settings"))
        seen[ident] = seen.get(ident, 0) + 1
        suite = f"{r['benchmark']} ({r['variant']})" if r.get("variant") else r["benchmark"]
        out.append(record(
            "published", path, ident if seen[ident] == 1 else f"{ident}|{seen[ident]}", benchmark=r["benchmark"],
            suite=suite, model=r["model"], score_pct=r["score"], settings=r.get("settings"), provider=r["publisher"],
            publisher=r["publisher"], source_type=r["source_type"], published=r.get("published"), url=r["url"],
            note=f"Published figure, not measured here. Read on {r.get('collected') or data['collected']}."))
    return out


def origin_of(name: str) -> str:
    """Our build, a stock model, or not recorded: from the listed evidence only."""
    path = RESULTS / "pack_origins.json"
    rules = json.loads(path.read_text(encoding="utf-8"))["rules"] if path.exists() else []
    name = re.sub(r"^.*?(MMAScout-Nvidia(-Pascal)?|MMAScout) · ", "", str(name or ""))
    return next((r["origin"] for r in rules if re.search(r["match"], name, re.I)), "build not recorded")


def engine_label(engine, version=None, build=None) -> str:
    """The engine as it should read on the page: name, version, and our own build where one was recorded."""
    text = str(engine or "").strip() or "engine not recorded"
    if version and str(version) not in text:
        text = f"{text} {version}"
    if build:
        text = f"{text}, {build}"
    elif "Radiance" in text and "MMAScout" not in text:
        text = f"{text}, MMAScout-Strix build not recorded"
    elif "MMAScout-Nvidia" in text and not version and not re.search(r"v\d|\d\.\d", text):
        text = f"{text}, version not recorded"
    return text


def describe(records: list[dict]) -> None:
    for r in records:
        if r["kind"] == "published" or (r.get("provider") and not str(r["provider"]).startswith("Local")):
            continue
        version = r.get("engine_version")
        if not version and r["kind"] == "screen" and r.get("engine") == "MMAScout-Nvidia" and str(r.get("measured", "")).startswith("2026-12-23") and "5060" in str(r.get("machine")):
            version = r["engine_version"] = "v0.9.0"   # the one binary every screen on this machine used that day
        r["engine"] = engine_label(r.get("engine"), version, r.get("engine_build"))
        r["origin"] = r.get("origin") or origin_of(r.get("pack") or r.get("model"))


def screen_status(records: list[dict]) -> None:
    """Mark every record of a model setup that has been quick-screened on that machine as passed or failed."""
    found = list(pick_settings.rows())
    verdicts = pick_settings.judge(found)
    keys = {}
    engine_kind = lambda e: "llama" if "llama" in str(e or "").lower() else "other"
    norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s or "").lower().replace(".basalt", "").replace(".gguf", ""))
    scores = {r["label"]: round(r["pct"]) for r in found if r["reference"] and r["complete"]}
    for r in records:
        if r["kind"] != "screen":
            continue
        for (machine, label), (passed, reason, _, _) in verdicts.items():
            if label == r.get("label"):
                r["screen"] = "passed" if passed else f"failed: {reason}"
                r["screen_score"] = scores.get(label)  # the reference setting, the same conditions for every model
                setup = (r.get("machine"), r["family"], engine_kind(r.get("engine")))
                if r.get("pack"):
                    keys[setup + (norm(r["pack"]),)] = (r["screen"], r["screen_score"])
                if r.get("pack_gib"):
                    keys[setup + (round(r["pack_gib"], 1),)] = (r["screen"], r["screen_score"])
    for r in records:
        if r["kind"] == "screen":
            continue
        setup = (r.get("machine"), r["family"], engine_kind(r.get("engine")))
        found = keys.get(setup + (norm(r.get("pack")),)) if r.get("pack") else None
        if not found and r.get("pack_gib"):
            found = keys.get(setup + (round(float(r["pack_gib"]), 1),))
        if found:
            r["screen"], r["screen_score"] = found
        else:
            r.pop("screen", None)
            r.pop("screen_score", None)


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
        if base and r["kind"] == "screen" and base.get("n") != r.get("n"):
            # every screen asks the same questions in the same order: compare the ones both have
            n = min(base["n"], r["n"])
            shared = base["per_item"][:n]
            base = {**base, "n": r["n"], "per_item": shared, "score_pct": round(100 * shared.count("1") / n, 1)}
            if r["n"] != n:
                continue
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
                   "baseline_score_pct", "diff_pts", "gained", "lost", "result", "screen", "screen_score")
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
    current = (from_testing_files() + from_gauntlet_files() + from_saved_files() + from_quick_screens() + from_techniques()
               + from_references()
               + from_published())
    describe(current)
    records = merge(current, before.get("records", []), now)
    for r in records:
        r["family"] = family(r)
    compare(records)
    screen_status(records)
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
