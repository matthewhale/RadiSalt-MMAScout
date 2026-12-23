"""The under-5-minute screen: is a model, engine change or setting worth testing further?

Works against any OpenAI-compatible server. Same questions in the same order every time, so two runs can be compared question by
question. Records score, tok/s, peak VRAM, peak RAM and drive reads. Model replies are kept outside the repo.

  server already running:
    python benchmarks/quick_screen.py --url http://127.0.0.1:8080 --machine MYPC --label qwen4-iq3 \
        --model Qwen4-35B-A3B --pack IQ3_XXS --engine "llama.cpp b13468"
  let the script start and stop the server (also measures load memory and drive reads):
    ... --launch "llama-server -m model.gguf --port 8080 -c 16384 --jinja"
  several settings on one loaded model:  --temps 0,0.3,0.7,1.0 --efforts low,medium
  compare with an earlier run:           --baseline benchmarks/results/quick_screen/MYPC/qwen4-base.json

Optional: pip install psutil (RAM and drive reads). VRAM needs nvidia-smi.
"""
import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

try:
    import psutil
except ImportError:
    psutil = None

ROOT = Path(__file__).resolve().parent
PROBE = ROOT / "question_sets" / "quick_probe_v1.json"


def vram_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


class Meter(threading.Thread):
    """Peaks of GPU memory and system RAM, and bytes read from the drives, sampled once a second."""

    def __init__(self):
        super().__init__(daemon=True)
        self.done = threading.Event()
        self.base_vram = vram_mib()
        self.base_ram = psutil.virtual_memory().used if psutil else None
        self.base_disk = self.disk()
        self.peak_vram, self.peak_ram = self.base_vram or 0, self.base_ram or 0

    @staticmethod
    def disk():
        counters = psutil.disk_io_counters() if psutil else None
        return counters.read_bytes if counters else None

    def run(self):
        while not self.done.wait(1.0):
            self.peak_vram = max(self.peak_vram, vram_mib() or 0)
            if psutil:
                self.peak_ram = max(self.peak_ram, psutil.virtual_memory().used)

    def disk_gib(self, since):
        now = self.disk()
        return None if now is None or since is None else round((now - since) / 2**30, 2)

    def report(self):
        return {"vram_before_mib": self.base_vram, "vram_peak_mib": self.peak_vram or None,
                "ram_added_gib": round((self.peak_ram - self.base_ram) / 2**30, 2) if psutil else None}


def ready(url, proc, timeout_s):
    end = time.time() + timeout_s
    while time.time() < end:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url + "/health", timeout=3) as r:
                if json.loads(r.read().decode() or "{}").get("loaded", True):
                    return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def ask(args, prompt, temp, effort):
    if "pascal" in args.engine.lower():
        return ask_raw(args, prompt, temp)
    body = {"model": args.api_model, "messages": [{"role": "user", "content": prompt}], "temperature": temp,
            "top_p": 0.95, "max_tokens": args.max_tokens, "seed": args.seed, "reasoning_effort": effort}
    if args.engine.lower().startswith("llama"):  # llama.cpp takes the effort level through the chat template
        body["chat_template_kwargs"] = {"reasoning_effort": effort, "enable_thinking": True}
    if args.extra:
        body.update(json.loads(args.extra))
    req = urllib.request.Request(args.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r:
        reply = json.loads(r.read().decode())
    choice = reply["choices"][0]
    message = choice["message"]
    return (message.get("content") or "", message.get("reasoning_content") or message.get("reasoning") or "",
            choice.get("finish_reason"), int(reply.get("usage", {}).get("completion_tokens", 0)),
            time.perf_counter() - start)


def ask_raw(args, prompt, temp):
    """MMAScout-Pascal's chat route writes an empty think block, so send the prompt ourselves to keep thinking on."""
    body = {"temperature": temp, "top_p": 0.95, "max_tokens": args.max_tokens,
            "prompt": f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n"}
    req = urllib.request.Request(args.url + "/v1/completions", data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=3600) as r:
        reply = json.loads(r.read().decode("utf-8", errors="replace"))
    choice = reply["choices"][0]
    thinking, ended, answer = choice.get("text", "").partition("</think>")
    return (answer, thinking, choice.get("finish_reason"),
            int(reply.get("usage", {}).get("completion_tokens", 0)), time.perf_counter() - start)


def final_answer(text):
    text = text.replace("*", "").replace("`", "")
    found = re.findall(r"(?i)answer\s*(?:is)?\s*:\s*(.+)", text) or re.findall(r"\\boxed\{(?:\\text\{)?([^}]*)", text)
    return found[-1].strip() if found else ""


def correct(item, reply):
    got, want = final_answer(reply), item["answer"]
    if item["kind"] == "knowledge":
        found = re.match(r"\(?([A-J])\b", got)
        return bool(found) and found[1] == want
    got = got.strip(" .\"'$<>")
    if re.fullmatch(r"-?\d+", want):
        number = re.match(r"\$?\s*(-?\d[\d,]*)(?:\.0+)?(?![\d.])", got)
        return bool(number) and int(number[1].replace(",", "")) == int(want)
    word = re.match(r"(?:the\s+)?([A-Za-z]+)", got, re.I)
    return bool(word) and word[1].lower() == want.lower()


def sign_test(wins, losses):
    n = wins + losses
    return 1.0 if not n else min(1.0, 2.0 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)


def compare(base, run):
    before = {i["id"]: i["ok"] for i in base["items"]}
    common = [i for i in run["items"] if i["id"] in before]
    gained = sum(i["ok"] and not before[i["id"]] for i in common)
    lost = sum(before[i["id"]] and not i["ok"] for i in common)
    p = sign_test(gained, lost)
    net = gained - lost
    verdict = ("helps" if net > 0 else "hurts") if p < 0.05 else \
        ("leans better, test more" if net >= 3 else "leans worse, test more" if net <= -3 else "no difference seen")
    speed = round((run["tok_s"] / base["tok_s"] - 1) * 100, 1) if base.get("tok_s") and run.get("tok_s") else None
    return {"questions": len(common), "gained": gained, "lost": lost, "p": round(p, 3), "verdict": verdict,
            "tok_s_change_pct": speed}


def run_setting(args, items, temp, effort, raw, limit_s):
    start, rows = time.time(), []
    for item in items:
        if time.time() - start > limit_s:
            print(f"    time limit: stopped after {len(rows)} of {len(items)}", flush=True)
            break
        try:
            content, reasoning, finish, tokens, seconds = ask(args, item["prompt"], temp, effort)
        except Exception as exc:
            print(f"    {item['id']}: request failed: {exc}", flush=True)
            content, reasoning, finish, tokens, seconds = "", "", "error", 0, 0.0
            if len(rows) >= 2 and all(r["finish"] == "error" for r in rows[-2:]):
                break
        ok = correct(item, content)
        rows.append({"id": item["id"], "kind": item["kind"], "ok": ok, "tokens": tokens, "seconds": round(seconds, 2),
                     "finish": finish, "thought": bool(reasoning.strip())})
        raw.write(json.dumps({"label": args.label, "temp": temp, "effort": effort, "id": item["id"],
                              "content": content, "reasoning": reasoning}) + "\n")
        raw.flush()
        right = sum(r["ok"] for r in rows)
        print(f"    [t={temp} {effort}] {len(rows):2d}/{len(items)} {'ok  ' if ok else 'miss'} running={right}/{len(rows)} "
              f"{tokens:5d} tok {seconds:5.1f}s {tokens / max(seconds, 1e-9):6.1f} tok/s", flush=True)
    good = [r for r in rows if r["finish"] != "error"]
    tokens, seconds = sum(r["tokens"] for r in good), sum(r["seconds"] for r in good)
    kinds = {k: f"{sum(r['ok'] for r in rows if r['kind'] == k)}/{sum(r['kind'] == k for r in rows)}"
             for k in ("knowledge", "math", "language")}
    return {"temperature": temp, "effort": effort, "seed": args.seed, "n": len(rows),
            "right": sum(r["ok"] for r in rows), "by_kind": kinds, "tokens": tokens, "seconds": round(seconds, 1),
            "tok_s": round(tokens / seconds, 1) if seconds else None,
            "cut_off": sum(r["finish"] == "length" for r in rows), "errors": sum(r["finish"] == "error" for r in rows),
            "thought_on": sum(r["thought"] for r in rows), "items": rows,
            "measured": time.strftime("%Y-%m-%d %H:%M")}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--label", required=True, help="short name of this configuration, used as the file name")
    p.add_argument("--machine", required=True)
    p.add_argument("--model", required=True, help="model family and size, for example Qwen4-35B-A3B")
    p.add_argument("--api-model", help="name the server expects, if different")
    p.add_argument("--pack", default="", help="quantization or pack file name (no folders)")
    p.add_argument("--engine", required=True)
    p.add_argument("--pack-gib", type=float, help="size of the pack on disk")
    p.add_argument("--engine-version", help="engine version and, for our own engines, build or commit; read from "
                                            "the --launch program when left out")
    p.add_argument("--origin", choices=["mmascout", "stock-converted", "stock"],
                   help="our own build of the model, a stock quant in our pack format, or a stock file")
    p.add_argument("--method", default="", help="the change being tested; empty for a baseline")
    p.add_argument("--hw", default="")
    p.add_argument("--idea", "--feature", dest="idea", default="", help="id of the idea under test, from benchmarks/ideas/")
    p.add_argument("--note", default="")
    p.add_argument("--temps", default="0.7")
    p.add_argument("--efforts", default="low")
    p.add_argument("--settings", help="effort:temperature pairs, e.g. low:0.7,low:0,medium:0.6 (first is the reference)")
    p.add_argument("--sweep-n", type=int, help="questions for every setting after the first")
    p.add_argument("--sweep-time", type=float, help="seconds for every setting after the first")
    p.add_argument("--stop-below-tps", type=float, default=0, help="skip the other settings if the first is slower")
    p.add_argument("--stop-below-right", type=int, default=0, help="or scores fewer than this")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--append", action="store_true", help="add these settings to an existing result file")
    p.add_argument("--time-limit", type=float, default=300, help="seconds per setting")
    p.add_argument("--n", type=int, default=32, help="questions, in order; 32 is the standard screen, 48 all of them")
    p.add_argument("--extra", help="JSON merged into each request")
    p.add_argument("--launch", help="command that starts the server")
    p.add_argument("--env", action="append", default=[], help="NAME=VALUE for the launched server; recorded")
    p.add_argument("--load-timeout", type=float, default=600)
    p.add_argument("--baseline", help="result file of an earlier run to compare against (its first setting)")
    p.add_argument("--out", help="default benchmarks/results/quick_screen/<machine>/<label>.json")
    args = p.parse_args()
    args.api_model = args.api_model or args.model
    out = Path(args.out) if args.out else ROOT / "results" / "quick_screen" / args.machine / f"{args.label}.json"
    items = json.loads(PROBE.read_text(encoding="utf-8"))["items"][:args.n]
    flags = dict(e.split("=", 1) for e in args.env)
    if not args.engine_version and args.launch:
        program = re.match(r'\s*("[^"]+"|\S+)', args.launch)[1].strip('"')
        try:
            asked = subprocess.run([program, "--version"], capture_output=True, text=True, timeout=60)
            args.engine_version = next((x.strip() for x in (asked.stdout + asked.stderr).splitlines()
                                        if re.search(r"\d+\.\d+|build \d+", x)), None)
        except Exception:
            pass
    if not args.engine_version:
        p.error("say which engine version served this run: --engine-version")
    origin = {"mmascout": "MMAScout build", "stock-converted": "stock quant in our pack format",
              "stock": "stock quant (publisher's file)"}.get(args.origin)
    base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))["runs"][0] if args.baseline else None

    meter = Meter()
    meter.start()
    proc = None
    result = {"test": "quick_probe_v1", "label": args.label, "machine": args.machine, "hw": args.hw,
              "model": args.model, "pack": args.pack, "pack_gib": args.pack_gib, "engine": args.engine, "method": args.method,
              "engine_version": args.engine_version, "origin": origin, "idea": args.idea,
              "flags": flags, "note": args.note, "baseline": Path(args.baseline).stem if args.baseline else None,
              "runs": []}
    if args.append and out.exists():
        result["runs"] = json.loads(out.read_text(encoding="utf-8"))["runs"]
    raw_path = Path(tempfile.gettempdir()) / f"quick_screen_{args.label}.jsonl"
    try:
        start = time.time()
        if args.launch:
            log = open(Path(tempfile.gettempdir()) / f"quick_screen_{args.label}.server.log", "w", encoding="utf-8")
            command = args.launch if os.name == "nt" else shlex.split(args.launch)
            proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **flags})
        if not ready(args.url, proc, args.load_timeout):
            sys.exit(f"server not ready at {args.url}")
        resources = result["resources"] = (json.loads(out.read_text(encoding="utf-8")).get("resources", {})
                                          if args.append and out.exists() else {})
        reference_resources = args.append and bool(resources)   # a sweep must not replace the screen's own figures
        if args.launch and not args.append:
            resources["load_s"] = round(time.time() - start)
            resources["load_drive_read_gib"] = meter.disk_gib(meter.base_disk)
        try:
            ask(args, "Reply OK.", 0.0, (args.settings or args.efforts).split(",")[0].split(":")[0])  # warm up, not scored
        except Exception as exc:
            print(f"    warm-up failed: {exc}", flush=True)
        with raw_path.open("a" if args.append else "w", encoding="utf-8") as raw:
            if args.settings:
                grid = [(s.split(":")[0], float(s.split(":")[1])) for s in args.settings.split(",")]
            else:
                grid = [(e, float(t)) for e in args.efforts.split(",") for t in args.temps.split(",")]
            for index, (effort, temp) in enumerate(grid):
                    if index == 1:
                        first = result["runs"][0]
                        if (first["tok_s"] or 0) < args.stop_below_tps or first["right"] < args.stop_below_right:
                            result["stopped"] = (f"first setting {first['right']}/{first['n']} at {first['tok_s']} tok/s: "
                                                 "below the bar for a settings sweep")
                            out.write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
                            print(f">>> {args.label}: {result['stopped']}", flush=True)
                            break
                    part = items[:args.sweep_n] if index and args.sweep_n else items
                    limit = args.sweep_time if index and args.sweep_time else args.time_limit
                    setting_disk = meter.disk()
                    run = run_setting(args, part, temp, effort, raw, limit)
                    run["drive_read_gib"] = meter.disk_gib(setting_disk)   # this setting only
                    if base:
                        run["against_baseline"] = compare(base, run)
                    elif result["runs"]:
                        run["against_first_setting"] = compare(result["runs"][0], run)
                    result["runs"].append(run)
                    if reference_resources:
                        result["sweep_resources"] = meter.report()
                    else:
                        resources.update(meter.report())
                        resources.setdefault("run_drive_read_gib", run["drive_read_gib"])
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
                    c = run.get("against_baseline") or run.get("against_first_setting")
                    print(f">>> {args.label} t={temp} {effort}: {run['right']}/{run['n']} {run['by_kind']} "
                          f"{run['tok_s']} tok/s | VRAM {resources.get('vram_peak_mib')} MiB, RAM +"
                          f"{resources.get('ram_added_gib')} GiB, drive {run['drive_read_gib']} GiB"
                          + (f" | +{c['gained']}/-{c['lost']} {c['verdict']}" if c else ""), flush=True)
    finally:
        meter.done.set()
        if proc is not None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
            else:
                proc.terminate()
            time.sleep(8)


if __name__ == "__main__":
    main()
