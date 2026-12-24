"""Write docs/IDEA_LOG.md: every idea for making models smarter, faster or smaller, and what became of it.

Ideas are one file each in benchmarks/ideas/<id>.json, so machines can add them without clashing. Screen results are
read from the quick-screen files and are tied to one chip, model and engine; they are never carried over to another.

    python tools/idea_log.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from pick_settings import reference_index  # noqa: E402

SECTIONS = [  # state, heading, what it tells the reader
    ("mainlined", "In the release", "Merged into the engine."),
    ("works", "Works", "Measured gain, on the chip and model named. Test it first on a new architecture."),
    ("testing", "Being tested", "Screens running or queued."),
    ("mixed", "Mixed", "Helps in one way and costs in another, or the gain is within noise."),
    ("idea", "Not tried yet", "Ideas waiting for a build or a test."),
    ("built, not measured", "Built but not measured", "Code exists; there is no result to judge it by."),
    ("ruled out", "Ruled out", "Do not retry on the chip and model named unless something material has changed, and say "
                               "what changed. On other chips or models, retry only for a stated reason."),
    ("not testable", "Cannot be tested", "Why is given in the result column."),
]


def ideas() -> dict[str, dict]:
    return {f.stem: json.loads(f.read_text(encoding="utf-8"))
            for f in sorted((ROOT / "benchmarks" / "ideas").glob("*.json"))}


def measured() -> list[dict]:
    rows = []
    for f in sorted((ROOT / "benchmarks" / "results" / "quick_screen").glob("*/*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if not d.get("method"):
            continue
        run = d["runs"][reference_index(d["runs"])]
        change = run.get("against_baseline")
        if not change or d["method"].startswith("Repeat of"):
            continue
        rows.append({"name": d["method"], "idea": d.get("idea") or d.get("feature") or "",
                     "chip": d.get("hw") or d["machine"], "model": d["model"], "engine": d["engine"],
                     "baseline": d.get("baseline") or "", "tok_s": run.get("tok_s"),
                     "score": f'{run["right"]}/{run["n"]}', "n": run["n"], "gained": change["gained"], "lost": change["lost"],
                     "verdict": change["verdict"], "speed": change.get("tok_s_change_pct")})
    return rows


def baseline_repeats() -> list[dict]:
    """Later runs of an unchanged baseline, used to see whether a speed gap is only run-to-run noise."""
    repeats = []
    for f in sorted((ROOT / "benchmarks" / "results" / "quick_screen").glob("*/*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        method = str(d.get("method") or "")
        method_repeat = method.endswith(", repeat") or method.endswith("(repeat)")
        if not method.startswith("Repeat of") and not method_repeat:
            continue
        run = d["runs"][reference_index(d["runs"])]
        change = run.get("against_baseline") or {}
        if run.get("tok_s") is None or run.get("errors"):
            continue
        repeats.append({"chip": d.get("hw") or d["machine"], "model": d["model"], "engine": d["engine"],
                        "baseline": d.get("baseline") or "", "tok_s": run["tok_s"], "name": method,
                        "method_repeat": method_repeat and not method.startswith("Repeat of"),
                        "speed_vs_first": change.get("tok_s_change_pct")})
    return repeats


def candidate(row: dict, repeats: list[dict] | None = None) -> bool:
    """Worth longer tests: clearly better answers, or at least 15% faster without losing more than one question.

    The same settings run twice on Qwen4 differed by 9% in tok/s and 7 of 32 answers, so smaller gaps are noise.
    A speed gap does not count when a repeat of the same baseline already moved by 15% or more, unless this run
    is also 15% faster than that repeat."""
    faster = row["speed"] is not None and row["speed"] >= 15 and row["lost"] - row["gained"] <= 1
    if faster and repeats and row.get("tok_s"):
        same = [r for r in repeats if (r["chip"], r["model"], r["engine"], r["baseline"])
                == (row["chip"], row["model"], row["engine"], row.get("baseline") or "")]
        noisy = [r for r in same if not r.get("method_repeat") and abs(r.get("speed_vs_first") or 0) >= 15]
        if noisy:
            faster = all(row["tok_s"] >= r["tok_s"] * 1.15 for r in noisy)
            again = [r for r in (repeats or []) if r.get("method_repeat")
                     and (r["chip"], r["model"], r["engine"], r["baseline"])
                     == (row["chip"], row["model"], row["engine"], row.get("baseline") or "")
                     and r["name"].startswith(row["name"])]
            if faster and again:
                faster = all(r["tok_s"] >= base["tok_s"] * 1.15 for r in again for base in noisy)
    return row["verdict"] == "helps" or faster


def contradicted(row: dict, rows: list[dict]) -> bool:
    """A 32-question help is not a candidate once a 48-question confirmation of the same change does not help."""
    stem = row["name"].split(",")[0]
    for other in rows:
        if other is row or other.get("n", 0) < 48 or other["verdict"] == "helps":
            continue
        if (other["chip"], other["model"], other["engine"]) != (row["chip"], row["model"], row["engine"]):
            continue
        if other["name"].split(",")[0] == stem:
            return True
    return False


def table(head: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(c).replace("|", "/").replace("\n", " ") for c in r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def cells(r: dict) -> list:
    return [r["name"], r["chip"], r["model"], r["engine"], r["score"], f'+{r["gained"]} / -{r["lost"]}', r["verdict"],
            "" if r["speed"] is None else f'{r["speed"]:+.0f}%']


def write() -> Path:
    log, rows, repeats = ideas(), measured(), baseline_repeats()
    head = ["Change", "Chip", "Model", "Engine", "Right", "Gained / lost", "Answers", "Speed"]
    text = "# Idea log: what has been tried to make models smarter, faster or smaller\n\n"
    text += ("Written by `tools/idea_log.py` from `benchmarks/ideas/` and the saved quick screens; do not edit. "
             "Check here before trying something. A result holds only for the chip, model and engine it names.\n\n")
    text += ("The screen tables are built from saved runs. The result text of each idea was compiled from project "
             "notes and published upstream documents and has not all been audited; † marks entries whose figures could "
             "not be matched to a saved result. Re-measure those before relying on them.\n\n")
    text += " · ".join(f"[{title}](#{title.lower().replace(' ', '-').replace(',', '')}): "
                       f"{sum(d['state'] == state for d in log.values())}"
                       for state, title, _ in SECTIONS if any(d["state"] == state for d in log.values())) + "\n"
    good = [r for r in rows if candidate(r, repeats) and not contradicted(r, rows)]
    text += ("\n## Candidates for mainline\n\nFrom quick screens: clearly better answers, or 15% faster without losing "
             "more than one question. The same settings run twice on Qwen4 differed by 9% in speed and 7 of 32 "
             "answers. On Mistral MXFP4 the baseline itself repeated 19% and 22% faster than the first run, so a "
             "speed gap there counts only when a rerun is still at least 15% faster than the baseline rerun. "
             "Each still needs the longer tests and the owner's go-ahead.\n\n")
    text += table(head, [cells(r) for r in good]) if good else "None yet.\n"
    for state, title, meaning in SECTIONS:
        found = [(k, d) for k, d in log.items() if d["state"] == state]
        if not found:
            continue
        body = []
        for key, d in sorted(found, key=lambda kv: (kv[1]["goal"], kv[0])):
            name = f'**{d["title"]}** (`{key}`)' + ("" if d.get("checked", True) else " †") + (f', branch `{d["branch"]}`' if d.get("branch") else "")
            result = d.get("outcome", "")
            screens = sum(r["idea"] == key or bool(d.get("match") and re.search(d["match"], r["name"])) for r in rows)
            if screens:
                result += f" Quick screens: {screens}, listed below."
            if d.get("next"):
                result += f' Next: {d["next"]}'
            body.append([name, d["goal"], d["what"], d.get("where") or "", result])
        text += f"\n## {title}\n\n{meaning}\n\n"
        text += table(["Idea", "Goal", "What it is", "Where measured", "Result"], body)
    text += "\n## Every change screened\n\n"
    text += table(head, [cells(r) for r in sorted(rows, key=lambda r: (r["name"], r["chip"], r["model"]))]) if rows \
        else "None yet.\n"
    out = ROOT / "docs" / "IDEA_LOG.md"
    out.write_text(text, encoding="utf-8", newline="\n")
    return out


if __name__ == "__main__":
    print(write())
