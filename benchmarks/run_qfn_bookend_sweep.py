"""Head-to-head 0L / 1L / 2L / 3L / 4L MXFP8 bookend sweep on Qwen3.8-Flash-Next (QFN, 48 layers) UD-IQ1_S."""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_bookend_sweep as rbs

rbs.PORT = 8095
rbs.URL = f"http://127.0.0.1:{rbs.PORT}/v1/chat/completions"
rbs.SKIP_AIME = True

QFN_VARIANTS = [
    {
        "tag": "QFN_0L",
        "label": "QFN 0L · Plain UD-IQ1_S (0 MXFP8)",
        "bookends_per_end": 0,
        "mxfp8_layers": [],
        "pack": r"E:\Models\basalt\QFN-UD-IQ1_S.basalt",
    },
    {
        "tag": "QFN_1L",
        "label": "QFN 1L · UD-IQ1_S + 1L MXFP8 (0,47)",
        "bookends_per_end": 1,
        "mxfp8_layers": [0, 47],
        "pack": r"E:\Models\basalt\QFN-UD-IQ1_S-MX8-1L.basalt",
    },
    {
        "tag": "QFN_2L",
        "label": "QFN 2L · UD-IQ1_S + 2L MXFP8 (0,1,46,47)",
        "bookends_per_end": 2,
        "mxfp8_layers": [0, 1, 46, 47],
        "pack": r"E:\Models\basalt\QFN-UD-IQ1_S-MX8-2L.basalt",
    },
    {
        "tag": "QFN_3L",
        "label": "QFN 3L · UD-IQ1_S + 3L MXFP8 (0-2,45-47)",
        "bookends_per_end": 3,
        "mxfp8_layers": [0, 1, 2, 45, 46, 47],
        "pack": r"E:\Models\basalt\QFN-UD-IQ1_S-MX8-3L.basalt",
    },
    {
        "tag": "QFN_4L",
        "label": "QFN 4L · UD-IQ1_S + 4L MXFP8 (0-3,44-47)",
        "bookends_per_end": 4,
        "mxfp8_layers": [0, 1, 2, 3, 44, 45, 46, 47],
        "pack": r"E:\Models\basalt\QFN-UD-IQ1_S-MX8-4L.basalt",
    },
]


def clean_stop_server(proc, log_f):
    if proc is not None:
        try:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
        except Exception:
            pass
    try:
        log_f.close()
    except Exception:
        pass
    time.sleep(3)


def clean_unload_8081():
    for _ in range(30):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8081/health", timeout=5) as r:
                h = json.loads(r.read().decode("utf-8"))
            if h.get("loading"):
                time.sleep(3)
                continue
            if h.get("loaded"):
                req = urllib.request.Request(
                    "http://127.0.0.1:8081/v1/unload",
                    data=json.dumps({"model": "qwen4-35b-a3b-nvfp4-mx8-mmascout"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                urllib.request.urlopen(req, timeout=30).read()
                time.sleep(4)
                continue
            vram = rbs.query_vram_mib() or 0
            if vram < 2500:
                print(f"8081 unloaded cleanly (GPU used={vram} MiB)", flush=True)
                return
            time.sleep(2)
        except Exception:
            return


def start_qfn_server(pack_path, alias):
    cmd = [
        rbs.PY, "-m", "serve.server",
        "--engine-bin", rbs.ENGINE,
        "--model", pack_path,
        "--alias", alias,
        "--port", str(rbs.PORT),
        "--max-context", "65536",
        "--kv", "nvfp4",
        "--max-running", "4",
    ]
    log_path = rbs.OUT_DIR / f"qfn_bookend_{alias}.log"
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=rbs.SERVE_CWD, stdout=log_f, stderr=subprocess.STDOUT)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 600:
        if proc.poll() is not None:
            log_f.close()
            raise RuntimeError(f"Server exited early for {alias}; see {log_path}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{rbs.PORT}/health", timeout=2) as r:
                if r.status == 200 and json.loads(r.read().decode("utf-8")).get("loaded") is True:
                    return proc, log_f, round(time.perf_counter() - t0, 1)
        except Exception:
            pass
        time.sleep(2)
    clean_stop_server(proc, log_f)
    raise RuntimeError(f"Server timed out loading {alias}")


rbs.stop_server = clean_stop_server
rbs.start_server = start_qfn_server


def eval_qfn_variant(v):
    tag = v["tag"]
    out_file = rbs.OUT_DIR / f"qfn_bookend_{tag}.json"
    if out_file.exists():
        print(f"=== {v['label']} already exists, loading cached result ===", flush=True)
        return json.loads(out_file.read_text(encoding="utf-8"))

    pack_gib = round(os.path.getsize(v["pack"]) / (1024 ** 3), 3)
    print(f"\n=== Starting {v['label']} ({pack_gib} GiB) ===", flush=True)
    proc, log_f, load_s = start_qfn_server(v["pack"], tag)
    try:
        vram_mib = rbs.query_vram_mib()
        print(f"  Ready in {load_s}s | VRAM={vram_mib} MiB", flush=True)

        tps_1slot, tps_4slot = rbs.bench_throughput(tag)
        print(f"  Throughput: 1-slot={tps_1slot} tok/s | 4-slot agg={tps_4slot} tok/s", flush=True)

        if_ok, if_items = rbs.bench_ifeval(tag)
        print(f"  IFEval+JSON: {if_ok}/4", flush=True)

        gsm_ok, gsm_mean_tok, gsm_wall, gsm_res = rbs.bench_gsm8k50(tag)
        print(f"  GSM8K-50: {gsm_ok}/50 ({100*gsm_ok/50:.1f}%) | mean_tok={gsm_mean_tok} | wall={gsm_wall}s", flush=True)

        he_ok, he_mean_tok, he_wall, he_res = rbs.bench_humaneval50(tag)
        print(f"  HumanEval-50: {he_ok}/50 ({100*he_ok/50:.1f}%) | mean_tok={he_mean_tok} | wall={he_wall}s", flush=True)

        aime_ok, aime_trunc, aime_mean_tok, aime_wall, aime_res = rbs.bench_aime10(tag)
        print(f"  AIME-10: {aime_ok}/10 ({100*aime_ok/10:.1f}%) | trunc={aime_trunc} | mean_tok={aime_mean_tok} | wall={aime_wall}s", flush=True)

        result = {
            "tag": tag,
            "label": v["label"],
            "bookends_per_end": v["bookends_per_end"],
            "mxfp8_layer_count": len(v["mxfp8_layers"]),
            "mxfp8_layers": v["mxfp8_layers"],
            "pack_gib": pack_gib,
            "vram_mib": vram_mib,
            "load_s": load_s,
            "throughput": {"one_slot_tps": tps_1slot, "four_slot_agg_tps": tps_4slot},
            "ifeval": {"passed": if_ok, "total": 4, "pct": round(100 * if_ok / 4, 1), "items": if_items},
            "gsm8k50": {
                "passed": gsm_ok, "total": 50, "pct": round(100 * gsm_ok / 50, 1),
                "mean_tok": gsm_mean_tok, "wall_s": gsm_wall,
                "fails": [x["id"] for x in gsm_res if not x["ok"]],
                "items": gsm_res,
            },
            "humaneval50": {
                "passed": he_ok, "total": 50, "pct": round(100 * he_ok / 50, 1),
                "mean_tok": he_mean_tok, "wall_s": he_wall,
                "fails": [x["id"] for x in he_res if not x["ok"]],
                "items": he_res,
            },
            "aime10": {
                "passed": aime_ok, "total": 10, "pct": round(100 * aime_ok / 10, 1),
                "truncated": aime_trunc, "mean_tok": aime_mean_tok, "wall_s": aime_wall,
                "fails": [x["id"] for x in aime_res if not x["ok"]],
                "items": aime_res,
            },
        }
        out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    finally:
        clean_stop_server(proc, log_f)


def main():
    clean_unload_8081()
    all_results = []
    for v in QFN_VARIANTS:
        all_results.append(rbs.eval_variant(v))
    summary = {
        "base_quant": "Qwen3.8-Flash-Next (QFN, 48L) UD-IQ1_S",
        "hardware": "Single RTX 5060 Ti 16 GB + 64 GB RAM (--kv nvfp4, 65536 ctx, 4 slots)",
        "variants": all_results,
    }
    (rbs.OUT_DIR / "qfn_bookend_sweep.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== QFN BOOKEND SWEEP COMPLETE ===", flush=True)
    for r in all_results:
        print(
            f"  {r['tag']}: {r['pack_gib']} GiB | GSM8K={r['gsm8k50']['passed']}/50 | "
            f"HE={r['humaneval50']['passed']}/50 | AIME10={r['aime10']['passed']}/10 (tok={r['aime10']['mean_tok']}) | "
            f"IFEval={r['ifeval']['passed']}/4 | 1s={r['throughput']['one_slot_tps']} t/s",
            flush=True,
        )


if __name__ == "__main__":
    main()
