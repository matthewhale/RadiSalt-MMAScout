"""The running dataset: every published result, local and frontier, in docs/data/results.json and results.csv.

Records are never dropped. A changed record keeps its earlier values under "history", and one that has left its source
file is marked in_current_source=false.
"""
import ast
import csv
import datetime
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"
OUT = ROOT / "docs" / "data"

# one column per field of the CSV; the JSON also has per_item, checks and history
COLUMNS = ["record_id", "kind", "measured", "first_published", "updated", "in_current_source", "source_file",
           "result_file", "machine", "engine", "provider", "model", "pack", "pack_gib", "stage", "type", "suite",
           "change", "baseline_id", "effort", "thinking", "temperature", "max_tokens", "context", "settings",
           "passed", "n", "score_pct", "attempts", "tokens", "seconds", "tok_s", "tps1", "tps4", "prefill_tps",
           "load_s", "vram_mib", "ram_mib", "watts", "status", "note"]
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


def merge(current: list[dict], previous: list[dict], now: str) -> list[dict]:
    old = {r["record_id"]: r for r in previous}
    out = []
    bookkeeping = ("first_published", "updated", "history", "in_current_source")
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


def build() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "results.json"
    before = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    records = merge(from_testing_files() + from_gauntlet_files(), before.get("records", []), now)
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
    return len(records)


if __name__ == "__main__":
    print(f"{build()} records in {OUT}")
