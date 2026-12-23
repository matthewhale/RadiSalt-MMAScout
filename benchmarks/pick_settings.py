"""Rank the quick screens: which models are worth more time, and at which one or two settings.

A model goes further when a setting is at or above the speed floor and scores within a few questions of the best
model's score. Scores are compared as percentages because sweep settings may use fewer questions.

  python benchmarks/pick_settings.py [--min-tps 40] [--within 12] [--machine MYPC]
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results" / "quick_screen"


def reference_index(runs):
    """The run that decides pass or fail: the first run's setting, on its fullest attempt."""
    first = (runs[0]["effort"], runs[0]["temperature"])
    same = [i for i, r in enumerate(runs) if (r["effort"], r["temperature"]) == first and not r["errors"]]
    return max(same, key=lambda i: runs[i]["n"], default=0)


def rows(machine=None):
    for f in sorted(ROOT.glob(f"{machine or '*'}/*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("method"):
            continue
        reference = reference_index(d["runs"])
        for index, r in enumerate(d["runs"]):
            if not r["errors"] and (r["n"] >= 12 or (r["tok_s"] or 0) < 40):   # too slow is a result even on few questions
                yield {"machine": d["machine"], "label": d["label"], "model": d["model"], "pack": d["pack"],
                       "effort": r["effort"], "temp": r["temperature"], "pct": 100 * r["right"] / r["n"],
                       "n": r["n"], "tok_s": r["tok_s"] or 0, "reference": index == reference}


def judge(found, min_tps=40, within=12):
    """{(machine, label): (passed, reason, the one or two settings to carry on with, its best setting)}

    Pass or fail is decided on the reference setting (the first run's), the same for every model."""
    if not found:
        return {}
    fast_all = [r["pct"] for r in found if r["reference"] and r["tok_s"] >= min_tps]
    best = max(fast_all or [r["pct"] for r in found])
    by_label = {}
    for r in found:
        by_label.setdefault((r["machine"], r["label"]), []).append(r)
    out = {}
    for key, settings in by_label.items():
        fast = [r for r in settings if r["tok_s"] >= min_tps]
        picks = sorted(fast, key=lambda r: (-r["pct"], -r["n"], -r["tok_s"]))[:2]
        passed = any(r["reference"] and r["pct"] >= best - within for r in fast)
        reason = "passed" if passed else (f"under {min_tps:.0f} tok/s" if not fast else "scores too low")
        out[key] = (passed, reason, picks, max(settings, key=lambda r: r["pct"]))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--min-tps", type=float, default=40)
    p.add_argument("--within", type=float, default=12, help="percentage points below the best model that still counts")
    p.add_argument("--machine")
    args = p.parse_args()
    verdicts = judge(list(rows(args.machine)), args.min_tps, args.within)
    if not verdicts:
        print("no quick screens yet")
        return
    for (machine, label), (passed, reason, picks, top) in sorted(verdicts.items(), key=lambda kv: -kv[1][3]["pct"]):
        print(f"{'KEEP' if passed else 'drop: ' + reason:<28} {machine}/{label}: best {top['pct']:.0f}% at "
              f"{top['tok_s']:.0f} tok/s; " + ", ".join(
                  f"{r['effort']} t={r['temp']:g} {r['pct']:.0f}% (n={r['n']}) {r['tok_s']:.0f} tok/s" for r in picks))


if __name__ == "__main__":
    main()
