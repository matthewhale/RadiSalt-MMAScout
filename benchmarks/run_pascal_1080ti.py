"""Benchmark the GTX 1080 Ti (sm_61) runner and push the result to the repo, where the dashboard picks it up.

    python benchmarks/run_pascal_1080ti.py                 build if needed, measure, grade, commit, push
    python benchmarks/run_pascal_1080ti.py --download      also fetch the 32 GiB Qwen4 pack if none is found
    python benchmarks/run_pascal_1080ti.py --no-push       measure only

Measures decode speed and GPU memory, then runs the 8-question Hard Gauntlet with thinking on.  Only numbers and
pass marks are committed; the model's replies stay in benchmarks/results/pascal_raw/ on this machine.
"""
from __future__ import annotations

import argparse
import json
import re
import string
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from run_frontier_gauntlet import PROMPT  # noqa: E402

RESULT = ROOT / "benchmarks" / "results" / "pascal_1080ti.json"
RAW_DIR = ROOT / "benchmarks" / "results" / "pascal_raw"
BUILD_TREE = ROOT.parent / "RadiSalt-pascal-build"
BRANCH = "pascal-sm61-serve"
PACK_URL = ("https://huggingface.co/FlopSterStudios/RadiSalt-MMAScout/resolve/main/"
            "nvidia/qwen4-35b-a3b-nvfp4/Qwen4-35B-A3B-NVFP4-MMAScout.basalt")
GRADER = ("import json,sys; sys.path.insert(0, sys.argv[1]); from run_frontier_gauntlet import grade_one; "
          "print('@@' + json.dumps(grade_one(json.load(sys.stdin))))")


def run(cmd: list, **kw) -> subprocess.CompletedProcess:
    print("  >", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], **kw)


def gpu(field: str) -> str:
    try:
        out = subprocess.run(["nvidia-smi", "-i", "0", f"--query-gpu={field}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        return out.strip().splitlines()[0].strip()
    except (OSError, IndexError, subprocess.TimeoutExpired):
        return ""


def server_exe(given: str | None) -> Path:
    if given:
        return Path(given)
    exe = BUILD_TREE / "packages" / "pascal-1080ti" / "bin" / "mmascout_pascal_serve.exe"
    if exe.exists():
        return exe
    print(f"Building the 1080 Ti runner from branch {BRANCH} ...", flush=True)
    run(["git", "-C", ROOT, "fetch", "-q", "origin", BRANCH], check=True)
    if not BUILD_TREE.exists():
        run(["git", "-C", ROOT, "worktree", "add", "--detach", BUILD_TREE, f"origin/{BRANCH}"], check=True)
    run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
         BUILD_TREE / "packages" / "pascal-1080ti" / "build_and_test_1080ti.ps1"])
    if not exe.exists():
        sys.exit("The build did not produce mmascout_pascal_serve.exe. It needs CUDA Toolkit 12.x and the "
                 "Visual Studio 2022 C++ Build Tools; see the messages above.")
    return exe


def find_pack(given: str | None, download: bool) -> Path:
    if given:
        return Path(given)
    found = []
    for letter in string.ascii_uppercase[2:]:
        for base in (Path(f"{letter}:/Models"), Path(f"{letter}:/models/basalt"), ROOT / "models"):
            if base.exists():
                found += base.rglob("Qwen4-35B-A3B*NVFP4*.basalt")
    # this runner reads NVFP4 but not the MXFP8 layers of the "-MX8" packs
    usable = sorted({p for p in found if "MX8" not in p.name.upper()})
    if usable:
        return usable[0]
    target = ROOT / "models" / "Qwen4-35B-A3B-NVFP4-MMAScout.basalt"
    if download:
        target.parent.mkdir(exist_ok=True)
        print("Downloading the Qwen4 NVFP4 pack (32 GiB, resumes if interrupted) ...", flush=True)
        run(["curl.exe", "-L", "-C", "-", "-o", target.with_suffix(".part"), PACK_URL], check=True)
        target.with_suffix(".part").rename(target)
        return target
    sys.exit("No usable pack found. Run again with --download, or point at one with --model <path.basalt>.")


def complete(url: str, prompt: str, max_tokens: int, temperature: float) -> dict:
    """One raw completion, with a once-a-minute sign of life because this server does not stream."""
    body = json.dumps({"max_tokens": max_tokens, "temperature": temperature, "prompt": prompt},
                      ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url + "/v1/completions", data=body, headers={"Content-Type": "application/json"})
    done, start = threading.Event(), time.time()

    def alive() -> None:
        while not done.wait(60):
            print(f"    still generating, {(time.time() - start) / 60:.0f} min, GPU {gpu('utilization.gpu')}% "
                  f"{gpu('memory.used')} MiB", flush=True)

    threading.Thread(target=alive, daemon=True).start()
    try:
        with urllib.request.urlopen(req) as resp:
            out = json.loads(resp.read().decode("utf-8", errors="replace"))
    finally:
        done.set()
    seconds = time.time() - start
    choice, usage = out["choices"][0], out.get("usage", {})
    return {"text": choice.get("text", ""), "finish": choice.get("finish_reason"), "seconds": seconds,
            "tokens": usage.get("completion_tokens", 0), "prompt_tokens": usage.get("prompt_tokens", 0)}


def chat_prompt(question: str) -> str:
    return f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n"


def answer_object(text: str) -> dict:
    """The first complete answer object after the thinking; without an end-of-thinking marker, the last one."""
    after = text.rsplit("</think>", 1)[-1]
    objects, start = [], after.find("{")
    while start >= 0:
        try:
            obj, end = json.JSONDecoder().raw_decode(after[start:])
            if isinstance(obj, dict) and "q1" in obj:
                objects.append(obj)
                start = after.find("{", start + end)
                continue
        except json.JSONDecodeError:
            pass
        start = after.find("{", start + 1)
    if not objects:
        return {}
    return objects[0] if "</think>" in text else objects[-1]


def grade(sub: dict) -> dict:
    """The dashboard's grader in a child process with a time limit, because it runs code the model wrote."""
    try:
        out = subprocess.run([sys.executable, "-c", GRADER, str(ROOT / "benchmarks")], input=json.dumps(sub),
                             capture_output=True, text=True, timeout=60).stdout
        return json.loads(out.rsplit("@@", 1)[1])
    except (subprocess.TimeoutExpired, IndexError, json.JSONDecodeError):
        return {"passed": 0, "total": 8, "pct": 0.0, "checks": {}}


def decode_speed(log: Path | None, result: dict) -> float:
    """Decode tok/s from the server's own log line; wall-clock speed if the log is not ours."""
    if log and log.exists():
        rates = re.findall(r"gen=\d+ tok \([\d.]+ ms, ([\d.]+) tok/s\)", log.read_text(errors="replace"))
        if rates:
            return float(rates[-1])
    return round(result["tokens"] / max(result["seconds"], 1e-9), 2)


def wait_ready(url: str, proc: subprocess.Popen | None, log: Path | None) -> None:
    for _ in range(900):
        if proc and proc.poll() is not None:
            sys.exit(f"The server stopped while loading. Last lines of {log}:\n" +
                     "\n".join(log.read_text(errors="replace").splitlines()[-15:]))
        try:
            urllib.request.urlopen(url + "/health", timeout=2).read()
            return
        except OSError:
            time.sleep(1)
    sys.exit("The server did not become ready within 15 minutes.")


def push(message: str) -> None:
    identity = []
    if not subprocess.run(["git", "-C", str(ROOT), "config", "user.email"], capture_output=True).stdout.strip():
        identity = ["-c", "user.name=Pascal 1080 Ti bench", "-c", "user.email=pascal-bench@users.noreply.github.com"]
    run(["git", "-C", ROOT, "add", RESULT], check=True)
    run(["git", "-C", ROOT, *identity, "commit", "-q", "-m", message, "--", RESULT], check=True)
    run(["git", "-C", ROOT, *identity, "pull", "--rebase", "--autostash", "-q", "origin", "main"], check=True)
    if run(["git", "-C", ROOT, "push", "-q", "origin", "HEAD:main"]).returncode:
        sys.exit("Push failed. Sign in to GitHub (a browser window normally opens), then run:  git push origin HEAD:main")
    print("Pushed. The dashboard rebuilds itself in a minute or two.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="path to a Qwen4 NVFP4 .basalt pack")
    ap.add_argument("--server-exe", help="an already built mmascout_pascal_serve.exe")
    ap.add_argument("--url", help="use a server that is already running, e.g. http://127.0.0.1:8080")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--attempts", type=int, default=1, help="gauntlet attempts (default 1)")
    ap.add_argument("--max-tokens", type=int, default=49152)
    ap.add_argument("--kv-pages", type=int, default=1024, help="context = pages x 64 tokens (default 65536)")
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args()

    if not args.no_push:  # fail before the long run, not after it
        run(["git", "-C", ROOT, "pull", "--rebase", "--autostash", "-q", "origin", "main"])
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    proc, log, pack = None, None, Path(args.model) if args.model else None
    url = args.url or "http://127.0.0.1:8097"
    peak = [0]
    stop = threading.Event()

    def watch() -> None:
        while not stop.wait(5):
            used = gpu("memory.used")
            peak[0] = max(peak[0], int(used) if used.isdigit() else 0)

    try:
        if not args.url:
            exe = server_exe(args.server_exe)
            pack = find_pack(args.model, args.download)
            log = RAW_DIR / "server.log"
            print(f"Loading {pack.name} ...", flush=True)
            with log.open("w", encoding="utf-8") as fh:
                proc = subprocess.Popen([str(exe), "--model", str(pack), "--port", "8097", "--kv-pages",
                                         str(args.kv_pages), "--vram-reserve", "512"], stdout=fh, stderr=fh)
        wait_ready(url, proc, log)
        threading.Thread(target=watch, daemon=True).start()

        print("Speed test ...", flush=True)
        r = complete(url, chat_prompt("Write a Python function that merges two sorted lists, then explain it."),
                     512, 0.0)
        tps = decode_speed(log, r)
        print(f"    {r['tokens']} tokens, {tps:.1f} tok/s decode", flush=True)

        attempts = []
        for i in range(1, args.attempts + 1):
            print(f"Hard Gauntlet attempt {i} of {args.attempts} (thinking on; this is the long part) ...", flush=True)
            r = complete(url, chat_prompt(PROMPT), args.max_tokens, 0.6)
            (RAW_DIR / f"gauntlet_{i}.txt").write_text(r["text"], encoding="utf-8")
            sub = answer_object(r["text"])
            if not sub and r["finish"] == "length":  # cut off before answering: no score
                g = {"passed": None, "total": 8, "pct": None, "checks": {}}
            else:
                g = grade(sub)
            score = "unscored (hit the token limit)" if g["passed"] is None else f"{g['passed']}/8"
            speed = decode_speed(log, r)
            print(f"    {score} | {r['tokens']} tokens | {r['seconds'] / 60:.1f} min | {speed:.1f} tok/s", flush=True)
            attempts.append({"passed": g["passed"], "total": 8, "pct": g["pct"], "tokens": r["tokens"],
                             "seconds": round(r["seconds"], 1), "tps": speed, "finish": r["finish"],
                             "checks": {k: {"pass": v["pass"]} for k, v in g["checks"].items()}})
    finally:
        stop.set()
        if proc:
            proc.terminate()

    name = gpu("name") or "GTX 1080 Ti"
    total = gpu("memory.total")
    RESULT.write_text(json.dumps({
        "measured_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gpu": name, "driver": gpu("driver_version"), "vram_total_mib": int(total) if total.isdigit() else None,
        "engine": "MMAScout-Nvidia-Pascal (sm_61)", "model": "Qwen4-35B-A3B NVFP4",
        "pack": pack.name if pack else None,
        "pack_gib": round(pack.stat().st_size / 2**30, 2) if pack and pack.exists() else None,
        "context": args.kv_pages * 64, "tps1": tps, "peak_vram_mib": peak[0] or None,
        "settings": f"thinking on, temperature 0.6, {args.max_tokens} token limit", "gauntlet": attempts,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {RESULT}")
    if args.no_push:
        print("Not pushed (--no-push).")
    else:
        scored = [a["passed"] for a in attempts if a["passed"] is not None]
        push(f"Pascal 1080 Ti benchmark: {tps:.1f} tok/s" + (f", gauntlet {scored[0]}/8" if scored else ""))


if __name__ == "__main__":
    main()
