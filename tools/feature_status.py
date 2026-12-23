"""Write docs/FEATURE_STATUS.md: every change tried, on which chip and model, and whether it worked.

Branch features are listed in benchmarks/features/<name>.json. Results come only from quick-screen files, so a verdict
is always tied to one chip, one model and one engine and is never carried over to another.

    python tools/feature_status.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from pick_settings import reference_index  # noqa: E402


def measured() -> list[dict]:
    rows = []
    for f in sorted((ROOT / "benchmarks" / "results" / "quick_screen").glob("*/*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if not d.get("method"):
            continue
        run = d["runs"][reference_index(d["runs"])]
        change = run.get("against_baseline")
        if not change or d["method"].startswith("Repeat of the baseline"):
            continue
        rows.append({"name": d["method"], "feature": d.get("feature") or "", "chip": d.get("hw") or d["machine"],
                     "model": d["model"], "engine": d["engine"], "score": f'{run["right"]}/{run["n"]}',
                     "gained": change["gained"], "lost": change["lost"], "verdict": change["verdict"],
                     "speed": change.get("tok_s_change_pct")})
    return rows


def candidate(row: dict) -> bool:
    """Worth longer tests: clearly better answers, or at least 10% faster without losing more than one question."""
    faster = row["speed"] is not None and row["speed"] >= 10 and row["lost"] - row["gained"] <= 1
    return row["verdict"] == "helps" or faster


def table(head: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(c).replace("|", "/") for c in r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def cells(r: dict) -> list:
    return [r["name"], r["chip"], r["model"], r["engine"], r["score"], f'+{r["gained"]} / -{r["lost"]}', r["verdict"],
            "" if r["speed"] is None else f'{r["speed"]:+.0f}%']


def write() -> Path:
    rows = measured()
    head = ["Change", "Chip", "Model", "Engine", "Right", "Gained / lost", "Answers", "Speed"]
    features = []
    for f in sorted((ROOT / "benchmarks" / "features").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        match = d.get("match")   # method names that test this feature, for runs made without --feature
        where = sorted({f'{r["chip"]} + {r["model"]}' for r in rows
                        if r["feature"] == f.stem or (match and re.search(match, r["name"]))})
        features.append([f.stem, f'`{d["branch"]}`', d["state"], d["what"], "; ".join(where) or "no quick screen"])
    good = [r for r in rows if candidate(r)]
    text = "# What has been tried, and where it works\n\n"
    text += ("Written by `tools/feature_status.py` from the saved quick screens; do not edit. A verdict holds only for the "
             "chip, model and engine in its row.\n\n## Features on branches\n\n")
    text += table(["Feature", "Branch", "State", "What it is", "Screened on"], features)
    text += "\n## Candidates for mainline\n\n"
    text += ("Clearly better answers, or 10% faster without losing more than one question. Each still needs the longer "
             "tests and the owner's go-ahead.\n\n")
    text += table(head, [cells(r) for r in good]) if good else "None yet.\n"
    text += "\n## Every change screened\n\n"
    text += table(head, [cells(r) for r in sorted(rows, key=lambda r: (r["name"], r["chip"], r["model"]))]) if rows \
        else "None yet.\n"
    out = ROOT / "docs" / "FEATURE_STATUS.md"
    out.write_text(text, encoding="utf-8", newline="\n")
    return out


if __name__ == "__main__":
    print(write())
