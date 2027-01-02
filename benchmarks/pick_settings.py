"""Rank the quick screens: which models are worth more time, and at which one or two settings.

Compare only the same first 32 questions of quick_probe_v1. A run that stopped early is not scored as a
percentage of the questions it reached: that percent is not comparable. It is marked as needing the full screen.

  python benchmarks/pick_settings.py [--min-tps 40] [--within 12] [--machine MYPC]
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results" / "quick_screen"
PROBE = Path(__file__).resolve().parent / "question_sets" / "quick_probe_v1.json"
IDS32 = [item["id"] for item in json.loads(PROBE.read_text(encoding="utf-8"))["items"][:32]]


def reference_index(runs):
    """The run that decides pass or fail: the first run's setting, on its fullest attempt."""
    first = (runs[0]["effort"], runs[0]["temperature"])
    same = [i for i, r in enumerate(runs) if (r["effort"], r["temperature"]) == first and not r["errors"]]
    return max(same, key=lambda i: runs[i]["n"], default=0)


def marks(run):
    return {item["id"]: bool(item.get("ok")) for item in run.get("items") or []}


def score32(run):
    """Right count on the shared first 32 questions, or None if any of those questions is missing."""
    got = marks(run)
    if any(qid not in got for qid in IDS32):
        return None
    return sum(got[qid] for qid in IDS32)


def rows(machine=None):
    for f in sorted(ROOT.glob(f"{machine or '*'}/*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("method") or not d.get("runs"):
            continue
        reference = reference_index(d["runs"])
        for index, r in enumerate(d["runs"]):
            right32 = score32(r)
            reached = sum(1 for qid in IDS32 if qid in marks(r))
            if r["errors"]:
                continue
            # Incomplete screens stay in the list so they can be marked, even when few questions finished.
            if right32 is None and reached == 0 and (r["tok_s"] or 0) >= 40:
                continue
            pct = None if right32 is None else 100 * right32 / 32
            yield {"machine": d["machine"], "label": d["label"], "model": d["model"], "pack": d["pack"],
                   "effort": r["effort"], "temp": r["temperature"], "pct": pct if pct is not None else 0,
                   "n": r["n"], "reached": reached, "complete": right32 is not None, "right32": right32,
                   "tok_s": r["tok_s"] or 0, "reference": index == reference}


def judge(found, min_tps=40, within=12):
    """{(machine, label): (passed, reason, the one or two settings to carry on with, its best setting)}

    Pass or fail is decided on the reference setting (the first run's), the same for every model.
    Only a finished 32-question screen can pass. A short run is marked for a full retest."""
    if not found:
        return {}
    fast_all = [r["pct"] for r in found if r["reference"] and r["complete"] and r["tok_s"] >= min_tps]
    best = max(fast_all or [r["pct"] for r in found if r["complete"]] or [0])
    by_label = {}
    for r in found:
        by_label.setdefault((r["machine"], r["label"]), []).append(r)
    out = {}
    for key, settings in by_label.items():
        complete = [r for r in settings if r["complete"]]
        fast = [r for r in complete if r["tok_s"] >= min_tps]
        picks = sorted(fast, key=lambda r: (-r["pct"], -r["tok_s"]))[:2]
        reference = next((r for r in settings if r["reference"]), settings[0])
        if not reference["complete"]:
            passed, reason = False, "needs full 32-question screen"
        elif not fast:
            passed, reason = False, f"under {min_tps:.0f} tok/s"
        elif any(r["reference"] and r["pct"] >= best - within for r in fast):
            passed, reason = True, "passed"
        else:
            passed, reason = False, "scores too low"
        top = reference if not reference["complete"] else max(complete, key=lambda r: (r["pct"], r["tok_s"]))
        out[key] = (passed, reason, picks, top)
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
        score = f"{top['right32']}/32" if top.get("complete") else f"reached {top.get('reached', top['n'])}/32"
        print(f"{'KEEP' if passed else 'drop: ' + reason:<36} {machine}/{label}: best {score} at "
              f"{top['tok_s']:.0f} tok/s; " + ", ".join(
                  f"{r['effort']} t={r['temp']:g} {r['right32']}/32 {r['tok_s']:.0f} tok/s" for r in picks))


if __name__ == "__main__":
    main()
