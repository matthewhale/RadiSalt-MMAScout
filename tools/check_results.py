"""Check every benchmarks/results/*_TESTING_DATA.md against benchmarks/TESTING_GUIDE.md.

Errors (exit code 1) would put something wrong or private on the public page; warnings are missing detail.
"""
import json
import re
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "benchmarks" / "results"
PRIVATE = {
    "local path": r"\b[A-Za-z]:\\|/home/|/Users/",
    "IP address": r"\b(?!0\.0\.0\.0|127\.0\.0\.1)(?:\d{1,3}\.){3}\d{1,3}\b",
    "access token": r"\b(?:hf_|sk-|ghp_|github_pat_)[A-Za-z0-9_-]{16,}",
}
WANTED = {
    "throughput": ("measured", "label", "pack_gib", "context", "tps1", "tps4", "thinking", "settings", "source"),
    "gauntlet": ("measured", "model", "passed", "total", "attempts", "thinking", "completion_tokens", "source"),
    "tests": ("measured", "type", "suite", "model", "pack", "change", "thinking", "n", "score_pct", "status", "source"),
}


def check(path: Path) -> tuple[list[str], list[str]]:
    text = path.read_text(encoding="utf-8")
    errors = [f"{name} in the file" for name, pattern in PRIVATE.items() if re.search(pattern, text)]
    block = re.search(r"```json\s*(\{.*?\})\s*```", text, re.S)
    try:
        data = json.loads(block.group(1))
    except (AttributeError, json.JSONDecodeError) as exc:
        return errors + [f"no readable json block ({exc})"], []
    warnings = [f"top of block: no {k}" for k in ("schema", "hw", "hwLabel", "engine", "engine_version") if k not in data]

    for section in WANTED:  # a speed row and a gauntlet row of the same pack may share an id
        ids = [r.get("id") for r in data.get(section, [])]
        errors += [f"id used twice in {section}: {i}" for i in sorted({i for i in ids if i and ids.count(i) > 1})]
    tests = {r.get("id"): r for r in data.get("tests", [])}
    for section, wanted in WANTED.items():
        for n, r in enumerate(data.get(section, [])):
            if not r.get("publish"):
                continue
            who = f"{section} {r.get('id') or n}"
            if not r.get("id"):
                errors.append(f"{who}: no id")
            missing = [k for k in wanted if r.get(k) in (None, "", [])]
            if missing:
                warnings.append(f"{who}: not recorded: {', '.join(missing)}")
            if section != "tests":
                continue
            if r.get("thinking") != "on":
                errors.append(f"{who}: published tests need thinking on")
            bits, passed, count = r.get("per_item"), r.get("passed"), r.get("n")
            if bits and (len(bits) != count or set(bits) - {"0", "1"} or bits.count("1") != passed):
                errors.append(f"{who}: per_item does not match passed and n")
            if passed is not None and count and r.get("score_pct") is not None:
                if abs(100 * passed / count - r["score_pct"]) > 0.11:
                    errors.append(f"{who}: score_pct does not match passed / n")
            if r.get("baseline_id"):
                base = tests.get(r["baseline_id"])
                if base is None:
                    errors.append(f"{who}: baseline {r['baseline_id']} is not in this file")
                elif (base.get("suite"), base.get("n")) != (r.get("suite"), r.get("n")):
                    errors.append(f"{who}: its baseline ran a different test")
    return errors, warnings


def main() -> int:
    failed = 0
    for path in sorted(RESULTS.glob("*_TESTING_DATA.md")):
        errors, warnings = check(path)
        failed += len(errors)
        print(f"{path.name}: {len(errors)} errors, {len(warnings)} warnings")
        for line in errors:
            print(f"  ERROR    {line}")
        for line in warnings:
            print(f"  warning  {line}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
