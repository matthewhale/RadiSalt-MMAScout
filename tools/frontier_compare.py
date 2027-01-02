"""Frontier models measured on our own tests, set beside local runs on the same questions.

Each benchmarks/results/*_reference.json holds one frontier model's graded answers. The dashboard and the local
canvas both read their comparison tables from here.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_dataset  # noqa: E402

RESULTS = build_dataset.RESULTS
PROBE = [i["id"] for i in json.loads(
    (build_dataset.ROOT / "benchmarks" / "question_sets" / "quick_probe_v1.json").read_text(encoding="utf-8"))["items"]]
SUITES = {"probe32": "Quick screen v1 (32)", "probe": "Quick screen v1 (48)", "hard14": "llmQualityGrader Hard-14",
          "simpleqa": "SimpleQA first 25", "hle": "HLE-Diamond first 5", "mmlu100": "MMLU-Pro fixed 100",
          "mmlu": "MMLU-Pro fixed 300", "aime": "AIME 2026 full (30)", "gsm8k": "GSM8K-100"}
NOTE = ("Every row in a table answered the same questions. Each local pack is shown once per engine and effort: "
        "its middle run when it was run more than once. Loop and recheck rows use the last pass. Ahead or behind "
        "needs a sign test on the questions gained and lost at p under 0.05.")


def _load(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def references():
    return [d for d in (_load(p) for p in sorted(RESULTS.glob("*_reference.json"))) if d.get("model")]


def suite_of(t):
    return SUITES.get(t.get("key"), t["suite"])


def gauntlet():
    """Frontier rows from the reference files, in the shape of frontier_hard_gauntlet.json."""
    return [{"model": r["model"], "provider": r["provider"], "detail": f"Measured {r['measured']}", **r["gauntlet"]}
            for r in references() if r.get("gauntlet")]


def _engine(d):
    e, v = d.get("engine") or "", d.get("engine_version") or ""
    return v if e and v.startswith(e) else build_dataset.engine_label(e, v)


def _local(d, what, got, effort, engine=None):
    return {"model": d.get("model") or "", "pack": Path(d.get("pack") or "").name, "gib": d.get("pack_gib"),
            "engine": engine or _engine(d),
            "machine": d.get("machine") or d.get("hw") or "", "hw": d.get("hw") or d.get("machine") or "",
            "effort": effort or "", "what": what, "got": got}


def _probe_runs():
    out = []
    for p in sorted((RESULTS / "quick_screen").glob("*/*.json")):
        d = _load(p)
        m = (d.get("method") or "").lower()
        if not d.get("runs") or (m and not m.startswith(("baseline", "repeat of", "repeat baseline"))):
            continue
        r = d["runs"][build_dataset.pick_settings.reference_index(d["runs"])]
        if r.get("right") is None or r.get("errors") or not r.get("thought_on"):
            continue
        out.append(_local(d, "baseline", {i["id"]: bool(i.get("ok")) for i in r.get("items") or []}, r.get("effort")))
    for p in sorted((RESULTS / "techniques").glob("*/*.json")):
        d = _load(p)
        if d.get("test") != "quick_probe_v1" or d.get("status") != "finished" or not d.get("summary"):
            continue
        effort = d["settings"].get("effort")
        levels = [s["level"] for s in d["summary"]]
        pick = levels if d["technique"] == "baseline" else levels[-1:]
        for level in pick:
            got = {i["id"]: bool(v["ok"]) for i in d["items"] for v in i["levels"] if v["level"] == level}
            what = "baseline" if d["technique"] == "baseline" else f"{d['what']}, {level}"
            out.append(_local(d, what, got, effort))
    return out


def _local_tests():
    out = {}
    records = build_dataset.from_testing_files() + build_dataset.from_saved_files()
    build_dataset.describe(records)
    for r in records:
        if r["kind"] != "test" or r.get("score_pct") is None or r.get("status") == "partial":
            continue
        if r.get("type") == "engine method" and r.get("change") != "baseline":
            continue
        if r.get("source_file", "").endswith(".json"):
            r = {**r, "pack": r["model"], "model": build_dataset.family(r)}
        out.setdefault(r["suite"], []).append(r)
        if r["suite"] == "MMLU-Pro fixed 300" and len(r.get("per_item") or "") == 300:
            bits = r["per_item"][:100]
            ok = bits.count("1")
            out.setdefault("MMLU-Pro fixed 100", []).append(
                {**r, "per_item": bits, "passed": ok, "n": 100, "score_pct": float(ok), "derived": True})
    for p in sorted((RESULTS / "techniques").glob("*/*.json")):
        d = _load(p)
        if d.get("test") == "MMLU-Pro fixed 100" and d.get("status") == "finished" and d.get("summary"):
            level = d["summary"][0 if d["technique"] == "baseline" else -1]["level"]
            bits = "".join("1" if v["ok"] else "0" for i in d["items"] for v in i["levels"] if v["level"] == level)
            ok = bits.count("1")
            out.setdefault(d["test"], []).append(
                {**d, "machine": d.get("hw"), "effort": d["settings"].get("effort"), "per_item": bits, "passed": ok,
                 "n": len(bits), "score_pct": round(100 * ok / len(bits), 1),
                 "engine": build_dataset.engine_label(d.get("engine"), d.get("engine_version")),
                 "what": "baseline" if d["technique"] == "baseline" else f"{d['what']}, {level}"})
    return out


def _versus(ref, bits):
    if not ref or not bits or len(ref) != len(bits):
        return ""
    g = sum(a == "0" and b == "1" for a, b in zip(ref, bits))
    l = sum(a == "1" and b == "0" for a, b in zip(ref, bits))
    v = "no clear difference" if build_dataset.sign_test(g, l) >= 0.05 else "ahead" if g > l else "behind"
    return f"{g - l:+d} (+{g} / -{l}), {v}"


def _row(model, pack, gib, engine, machine, effort, what, passed, n, pct, versus="", frontier=False, done=True):
    return {"model": model, "pack": pack or "", "gib": gib, "engine": engine or "", "machine": machine or "",
            "effort": effort or "", "what": what, "right": f"{passed}/{n}" if passed is not None else "",
            "pct": pct, "versus": versus, "frontier": frontier, "done": done}


def _middle(runs):
    runs = sorted(runs, key=lambda r: r["pct"])
    r = dict(runs[(len(runs) - 1) // 2])
    if len(runs) > 1:
        r["what"] += f", middle of {len(runs)} runs ({runs[0]['right'].split('/')[0]} to {runs[-1]['right']})"
    return r


def tables(refs=None, pending=()):
    """[{suite, reference, rows}]. pending: keys of tests still to come, shown with the local rows only."""
    refs = references() if refs is None else refs
    suites = {}
    for ref in refs:
        for t in ref["tests"]:
            if t.get("score_pct") is not None:
                suites.setdefault(suite_of(t), []).append((ref, t))
    for k in pending:
        suites.setdefault(SUITES[k], [])
    if not suites:
        return []
    order = list(SUITES.values())
    probes, local = _probe_runs(), _local_tests()
    out = []
    for suite in sorted(suites, key=lambda s: order.index(s) if s in order else len(order)):
        found = suites[suite]
        ref, t = next(((r, x) for r, x in found if x["status"] == "complete"), (None, None))
        bits = t.get("per_item") if t else None
        rows = []
        for r, x in found:
            done = x["status"] == "complete"
            what = "one attempt, no tools" if done else f"incomplete, {x['answered']} of {x['n']} answered"
            if x.get("abstained") is not None:
                what += f", declined {x['abstained']}"
            versus = "reference" if r is ref else _versus(bits, x.get("per_item")) if done else ""
            rows.append(_row(r["model"], "", None, r["provider"], "provider cloud", r["effort"], what,
                             x.get("passed"), x["answered"], x["score_pct"] if done else None, versus, True, done))
        groups = {}
        if suite.startswith("Quick screen v1"):
            ids = PROBE[:int(suite.split("(")[1].rstrip(")"))]
            for d in probes:
                if all(i in d["got"] for i in ids):
                    mine = "".join("1" if d["got"][i] else "0" for i in ids)
                    ok = mine.count("1")
                    groups.setdefault((d["pack"] or d["model"], d["machine"], d["engine"], d["effort"], d["what"]),
                                      []).append(_row(d["model"], d["pack"], d["gib"], d["engine"], d["hw"],
                                                      d["effort"], d["what"], ok, len(ids),
                                                      round(100 * ok / len(ids), 1), _versus(bits, mine)))
        else:
            for r in local.get(suite, []):
                what = r.get("what") or "baseline"
                if r.get("derived"):
                    what += ", first 100 of a 300-question run"
                if isinstance(r.get("seeds"), int) and r["seeds"] > 1:
                    what += f", {r['seeds']} seeds combined"
                row = _row(r["model"], r.get("pack"), r.get("pack_gib"), r.get("engine"), r.get("machine"),
                           r.get("effort"), what, r.get("passed"), r.get("n"), r["score_pct"],
                           _versus(bits, r.get("per_item")) or
                           (f'{r["score_pct"] - t["score_pct"]:+.1f} pts, no per-question results' if t else ""))
                groups.setdefault((row["pack"] or row["model"], row["machine"], row["engine"], row["effort"], what),
                                  []).append(row)
        rows += [_middle(g) for g in groups.values()]
        rows.sort(key=lambda r: (not r["done"], -(r["pct"] or 0), not r["frontier"]))
        out.append({"suite": suite, "reference": ref["model"] if ref else "", "rows": rows})
    return out
