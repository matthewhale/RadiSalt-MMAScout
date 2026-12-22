"""Run ifight4theusername/llmQualityGrader (74 deterministic prompts, full WSL bwrap + Node24 + g++15 sandbox)
across our flagship 2L MXFP8 bookend packs on RTX 5060 Ti 16 GB + 64 GB RAM,
then generate side-by-side comparison charts against the author's reference runs.
"""
import ctypes
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

PY = r"E:\Tools\basalt\basalt-v0.7.0-windows-x64\.venv\Scripts\python.exe"
ENGINE = r"E:\Projects\InferenceWork\basalt-latest\bin\basalt.exe"
SERVE_CWD = r"C:\Projects\RadiSalt-MMAScout\engines\cuda"
OUT_DIR = Path(r"C:\Projects\RadiSalt-MMAScout\benchmarks\results")
QFN_2L_DONE = OUT_DIR / "iq1s_bookend_QFN_2L.json"
PORT = 8095
WSL_HOST_IP = "172.18.128.1"

MODELS = [
    {
        "alias": "qwen4-35b-nvfp4-2l-mx8",
        "pack": r"E:\Models\basalt\Qwen4-35B-A3B-NVFP4-MX8-MMAScout.basalt",
        "effort": "high",
        "notes": "NVFP4 + 2L MXFP8 (0,1,38,39), RadiSalt CUDA, RTX 5060 Ti 16GB + 64GB RAM",
    },
    {
        "alias": "qwen4-35b-iq1s-2l-mx8",
        "pack": r"E:\Models\basalt\Qwen4-35B-A3B-UD-IQ1_S-MX8-Bookends.basalt",
        "effort": "high",
        "notes": "UD-IQ1_S + 2L MXFP8 (0,1,38,39), RadiSalt CUDA, RTX 5060 Ti 16GB + 64GB RAM",
    },
    {
        "alias": "qfn-iq1s-2l-mx8",
        "pack": r"E:\Models\basalt\QFN-UD-IQ1_S-MX8-2L.basalt",
        "effort": "default",
        "notes": "QFN UD-IQ1_S + 2L MXFP8 (0,1,46,47), RadiSalt CUDA, RTX 5060 Ti 16GB + 64GB RAM",
    },
]


def query_vram_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def query_ram_gib():
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    tot = round(m.ullTotalPhys / (1024 ** 3), 1)
    used = round((m.ullTotalPhys - m.ullAvailPhys) / (1024 ** 3), 1)
    return used, tot


def wait_for_qfn_2l_and_stop_sweep(qfn_pid=11336):
    if not QFN_2L_DONE.exists():
        print(f"Waiting for QFN 2L ({QFN_2L_DONE.name}) to finish before starting llmQualityGrader...", flush=True)
        while not QFN_2L_DONE.exists():
            time.sleep(10)
        print("QFN 2L finished! Stopping QFN 3L/4L sweep cleanly...", flush=True)
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(qfn_pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(4)


def stop_server(proc, log_f):
    if proc is not None:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
    try:
        log_f.close()
    except Exception:
        pass
    time.sleep(3)


def start_server(pack_path, alias):
    cmd = [
        PY, "-m", "serve.server",
        "--engine-bin", ENGINE,
        "--model", pack_path,
        "--alias", alias,
        "--host", "0.0.0.0",
        "--port", str(PORT),
        "--max-context", "65536",
        "--kv", "nvfp4",
        "--max-running", "4",
    ]
    log_path = OUT_DIR / f"lqg_{alias}.log"
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=SERVE_CWD, stdout=log_f, stderr=subprocess.STDOUT)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 600:
        if proc.poll() is not None:
            log_f.close()
            raise RuntimeError(f"Server exited early for {alias}; see {log_path}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200 and json.loads(r.read().decode("utf-8")).get("loaded") is True:
                    return proc, log_f, round(time.perf_counter() - t0, 1)
        except Exception:
            pass
        time.sleep(2)
    stop_server(proc, log_f)
    raise RuntimeError(f"Timed out loading {alias}")


def run_lqg(alias, effort, notes):
    bash_cmd = (
        'export PATH="$HOME/.local/node/bin:$PATH" && '
        'cd /mnt/e/Projects/InferenceWork/llmQualityGrader && '
        f'python3 run.py run --url http://{WSL_HOST_IP}:{PORT} '
        f'--model "{alias}" --effort "{effort}" --runs 1 --concurrency 4 '
        f'--max-tokens 32768 --seed 42 --temperature 0.0 --notes "{notes}"'
    )
    print(f"  Running WSL llmQualityGrader ({alias}, effort={effort})...", flush=True)
    res = subprocess.run(["wsl", "bash", "-c", bash_cmd], text=True)
    if res.returncode != 0:
        raise RuntimeError(f"llmQualityGrader failed for {alias} (exit {res.returncode})")


def main():
    wait_for_qfn_2l_and_stop_sweep()
    meta_records = []
    for m in MODELS:
        pack_gib = round(os.path.getsize(m["pack"]) / (1024 ** 3), 2)
        print(f"\n=== LQG 2L Shootout: {m['alias']} ({pack_gib} GiB) ===", flush=True)
        proc, log_f, load_s = start_server(m["pack"], m["alias"])
        try:
            vram_mib = query_vram_mib()
            ram_used, ram_tot = query_ram_gib()
            notes = f"{m['notes']} | VRAM {vram_mib} MiB | RAM {ram_used}/{ram_tot} GiB | Pack {pack_gib} GiB"
            print(f"  Ready in {load_s}s | VRAM={vram_mib} MiB | RAM={ram_used}/{ram_tot} GiB | Disk={pack_gib} GiB", flush=True)
            run_lqg(m["alias"], m["effort"], notes)
            meta_records.append({
                "alias": m["alias"],
                "pack_gib": pack_gib,
                "vram_mib": vram_mib,
                "ram_used_gib": ram_used,
                "ram_total_gib": ram_tot,
                "load_s": load_s,
            })
        finally:
            stop_server(proc, log_f)

    (OUT_DIR / "lqg_2l_shootout_hw.json").write_text(json.dumps(meta_records, indent=2), encoding="utf-8")

    # Generate native comparison + leaderboard charts
    gen_cmd = (
        'export PATH="$HOME/.local/node/bin:$PATH" && '
        'cd /mnt/e/Projects/InferenceWork/llmQualityGrader && '
        'python3 run.py leaderboard --select all && '
        'python3 run.py compare --select all'
    )
    subprocess.run(["wsl", "bash", "-c", gen_cmd], text=True)
    print("\n=== LQG 2L SHOOTOUT COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
