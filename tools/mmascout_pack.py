"""MMAScout Unified Bookend & Quant-Mix Packager (`tools/mmascout_pack.py`).

First-class CLI for building low-quant base + high-quant bookend models across BOTH:
  - `.gguf`   (Universal MoE & Dense GGUF bookend splicer — local OR 16-thread remote HF HTTP Range)
  - `.basalt` (RadiSalt CUDA MXFP8 bookend splicer wrapping engines/cuda/tools/convert/convert.py)

Examples:
  python tools/mmascout_pack.py list
  python tools/mmascout_pack.py inspect path/to/model.gguf
  python tools/mmascout_pack.py inspect path/to/model.basalt
  python tools/mmascout_pack.py splice-gguf --base low.gguf --donor high_or_url --bookends 2 --out mixed.gguf
  python tools/mmascout_pack.py splice-basalt --base base.basalt --checkpoint bf16_dir --bookends 2 --out mixed.basalt
  python tools/mmascout_pack.py build --preset nemochonk-95b-iq1s-2l-mxfp4 --out E:\\Models\\gguf\\out.gguf
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PRESETS_PATH = REPO_ROOT / "models" / "bookend_presets.json"
CONVERT_PY = REPO_ROOT / "engines" / "cuda" / "tools" / "convert" / "convert.py"

# ggml_type -> (name, block_size, type_size_bytes)
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0:  ("F32",     1,   4),
    1:  ("F16",     1,   2),
    2:  ("Q4_0",    32,  18),
    3:  ("Q4_1",    32,  20),
    6:  ("Q5_0",    32,  22),
    7:  ("Q5_1",    32,  24),
    8:  ("Q8_0",    32,  34),
    9:  ("Q8_1",    32,  36),
    10: ("Q2_K",    256, 84),
    11: ("Q3_K",    256, 110),
    12: ("Q4_K",    256, 144),
    13: ("Q5_K",    256, 176),
    14: ("Q6_K",    256, 210),
    15: ("Q8_K",    256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS",  256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S",   256, 50),
    20: ("IQ4_NL",  32,  18),
    21: ("IQ3_S",   256, 110),
    22: ("IQ2_S",   256, 82),
    23: ("IQ4_XS",  256, 136),
    24: ("I8",      1,   1),
    25: ("I16",     1,   2),
    26: ("I32",     1,   4),
    27: ("I64",     1,   8),
    28: ("F64",     1,   8),
    29: ("IQ1_M",   256, 56),
    30: ("BF16",    1,   2),
    34: ("TQ1_0",   256, 54),
    35: ("TQ2_0",   256, 66),
    39: ("MXFP4",   32,  17),
}

BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


def tensor_nbytes(dims: tuple[int, ...], ggml_t: int) -> int:
    ne = 1
    for d in dims:
        ne *= d
    if ggml_t not in GGML_TYPES:
        raise ValueError(f"Unsupported ggml_type id {ggml_t}")
    name, bs, ts = GGML_TYPES[ggml_t]
    if ne % bs != 0:
        raise ValueError(f"ne={ne} not divisible by block_size={bs} for {name}")
    return (ne // bs) * ts


def is_url(s: str) -> bool:
    return s.startswith("http://") or s.startswith("https://")


def parse_gguf_header_bytes(data: bytes) -> dict:
    pos = 0
    magic, ver, n_tensors, n_kv = struct.unpack_from("<4sIQQ", data, pos)
    if magic != b"GGUF":
        raise ValueError(f"Not a GGUF file (magic={magic!r})")
    pos += 24

    def rstr() -> str:
        nonlocal pos
        n = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
        s = data[pos : pos + n].decode("utf-8", "replace")
        pos += n
        return s

    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def read_scalar(t: int):
        nonlocal pos
        if t == 8:
            return rstr()
        if t == 4:
            v = struct.unpack_from("<I", data, pos)[0]; pos += 4; return v
        if t == 5:
            v = struct.unpack_from("<i", data, pos)[0]; pos += 4; return v
        if t == 10:
            v = struct.unpack_from("<Q", data, pos)[0]; pos += 8; return v
        if t in sizes:
            pos += sizes[t]
            return None
        if t == 9:
            et, ln = struct.unpack_from("<IQ", data, pos)
            pos += 12
            if et in sizes:
                pos += sizes[et] * ln
            else:
                for _ in range(ln):
                    read_scalar(et)
            return None
        raise ValueError(f"Unknown GGUF kv type {t}")

    align = 32
    kv_small: dict[str, object] = {}
    for _ in range(n_kv):
        k = rstr()
        t = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        v = read_scalar(t)
        if k == "general.alignment" and isinstance(v, int):
            align = v
        if k in ("general.architecture", "general.name", "general.file_type") or k.endswith(
            (".block_count", ".expert_count", ".expert_used_count")
        ):
            kv_small[k] = v

    kv_end = pos
    tensors = []
    for _ in range(n_tensors):
        name = rstr()
        nd = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        dims = struct.unpack_from(f"<{nd}Q", data, pos)
        pos += 8 * nd
        ggml_t, off = struct.unpack_from("<IQ", data, pos)
        pos += 12
        tensors.append({
            "name": name,
            "dims": dims,
            "type": ggml_t,
            "type_name": GGML_TYPES.get(ggml_t, (f"T{ggml_t}", 1, 1))[0],
            "offset": off,
            "nbytes": tensor_nbytes(dims, ggml_t),
        })

    data_off = ((pos + align - 1) // align) * align
    return {
        "version": ver,
        "align": align,
        "kv_end": kv_end,
        "meta_end": pos,
        "data_off": data_off,
        "kv": kv_small,
        "tensors": tensors,
    }


def normalize_url(url: str) -> str:
    """Convert Hugging Face web /blob/ URLs to /resolve/ download URLs."""
    u = url.strip()
    if "huggingface.co/" in u and "/blob/" in u:
        u = u.replace("/blob/", "/resolve/", 1)
    return u


def read_gguf_header(source: str) -> tuple[bytes, dict]:
    """Read GGUF header from a local path or HTTP URL, growing buffer if vocab is large."""
    if is_url(source):
        source = normalize_url(source)
    for nbytes in (4_000_000, 24_000_000, 64_000_000):
        try:
            if is_url(source):
                req = urllib.request.Request(source, headers={"Range": f"bytes=0-{nbytes - 1}"})
                try:
                    buf = urllib.request.urlopen(req, timeout=60).read()
                except urllib.error.HTTPError as e:
                    raise RuntimeError(
                        f"HTTP {e.code} fetching GGUF header from:\n  {source}\n"
                        "Check that the URL points to an exact .gguf file (on Hugging Face, Unsloth quants are often inside a subfolder like UD-IQ1_S/...)."
                    ) from e
            else:
                with open(source, "rb") as f:
                    buf = f.read(nbytes)
            return buf, parse_gguf_header_bytes(buf)
        except struct.error:
            continue
    raise RuntimeError(f"GGUF header exceeded 64 MiB for {source}")


def download_parallel(url: str, out_path: Path, workers: int = 32, start: int = 0, length: int | None = None):
    url = normalize_url(url)
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            final_url = resp.geturl()
            full_len = int(resp.headers["Content-Length"])
    except urllib.error.HTTPError as e:
        raise RuntimeError(
            f"HTTP {e.code} downloading:\n  {url}\n"
            "Verify the exact Hugging Face file URL (click the download arrow on HF -> Copy link address), "
            "or select a local .gguf file from Tab 1 (Find My Models)."
        ) from e
    total = full_len if length is None else length
    if out_path.exists() and out_path.stat().st_size == total:
        print(f"  [cache hit] {out_path.name} ({total / 1024**3:.2f} GiB)", flush=True)
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".part")
    prog_path = out_path.parent / ".mmascout_progress.json"
    with open(tmp, "wb") as f:
        f.truncate(total)

    parsed = urllib.parse.urlsplit(final_url)
    host = parsed.hostname or ""
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    req_path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    use_https = parsed.scheme == "https"
    ssl_ctx = ssl.create_default_context() if use_https else None

    chunk = 8 * 1024 * 1024 if total < 2 * 1024**3 else 32 * 1024 * 1024
    done = 0
    lock = threading.Lock()
    tls_local = threading.local()
    t0 = time.time()
    last = 0.0

    def _get_conn():
        conn = getattr(tls_local, "conn", None)
        if conn is None:
            conn = (
                http.client.HTTPSConnection(host, port, timeout=60, context=ssl_ctx)
                if use_https
                else http.client.HTTPConnection(host, port, timeout=60)
            )
            tls_local.conn = conn
        return conn

    def _reset_conn():
        conn = getattr(tls_local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            tls_local.conn = None

    def fetch(rel_s: int, rel_e: int):
        nonlocal done, last
        abs_s, abs_e = start + rel_s, start + rel_e
        expected = rel_e - rel_s + 1
        for attempt in range(6):
            try:
                conn = _get_conn()
                conn.request(
                    "GET",
                    req_path,
                    headers={"Range": f"bytes={abs_s}-{abs_e}", "Connection": "keep-alive"},
                )
                resp = conn.getresponse()
                buf = resp.read()
                if resp.status not in (200, 206) or len(buf) != expected:
                    raise IOError(f"HTTP {resp.status} / short read {len(buf)} != {expected}")
                with open(tmp, "r+b") as f:
                    f.seek(rel_s)
                    f.write(buf)
                with lock:
                    done += len(buf)
                    now = time.time()
                    if now - last >= 1.5 or done == total:
                        last = now
                        dt = max(now - t0, 0.1)
                        mbps = done / 1048576 / dt
                        eta_s = (total - done) / max(done / dt, 1)
                        print(
                            f"    {out_path.name}: {done / 1024**3:5.2f}/{total / 1024**3:.2f} GiB "
                            f"({100 * done / total:5.1f}%) | {mbps:5.1f} MB/s | ETA {eta_s / 60:4.1f}m",
                            flush=True,
                        )
                        try:
                            prog_path.write_text(
                                json.dumps({
                                    "file": out_path.name,
                                    "done_bytes": done,
                                    "total_bytes": total,
                                    "pct": round(100.0 * done / total, 1),
                                    "mbps": round(mbps, 1),
                                    "eta_s": round(eta_s, 1),
                                    "updated": time.strftime("%H:%M:%S"),
                                }),
                                encoding="utf-8",
                            )
                        except OSError:
                            pass
                return
            except Exception:
                _reset_conn()
                if attempt == 5:
                    raise
                time.sleep(0.5 * (attempt + 1))

    ranges = [(s, min(s + chunk - 1, total - 1)) for s in range(0, total, chunk)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(lambda se: fetch(*se), ranges))
    os.replace(tmp, out_path)


def analyze_gguf_layers(tensors: list[dict], max_blocks: int | None = None) -> dict:
    all_layers: set[int] = set()
    moe_layers: set[int] = set()
    ffn_layers: set[int] = set()
    layer_types: dict[int, set[str]] = {}
    for t in tensors:
        m = BLK_RE.match(t["name"])
        if not m:
            continue
        L = int(m.group(1))
        if max_blocks is not None and L >= max_blocks:
            continue
        sub = m.group(2)
        all_layers.add(L)
        if "_exps." in sub or "exps.weight" in sub:
            moe_layers.add(L)
            layer_types.setdefault(L, set()).add(t["type_name"])
        elif sub.startswith("ffn_") and sub.endswith(".weight"):
            ffn_layers.add(L)
            layer_types.setdefault(L, set()).add(t["type_name"])
    return {
        "all_layers": sorted(all_layers),
        "moe_layers": sorted(moe_layers),
        "ffn_layers": sorted(ffn_layers),
        "is_moe": len(moe_layers) > 0,
        "layer_types": {k: sorted(v) for k, v in sorted(layer_types.items())},
    }


def pick_bookend_layers(layer_list: list[int], bookends: int) -> list[int]:
    if bookends <= 0 or not layer_list:
        return []
    if 2 * bookends >= len(layer_list):
        return list(layer_list)
    return sorted(set(layer_list[:bookends] + layer_list[-bookends:]))


def select_target_tensors(tensors: list[dict], layers: set[int], scope: str, upgrade_embed: bool) -> set[str]:
    selected: set[str] = set()
    for t in tensors:
        name = t["name"]
        if upgrade_embed and name in ("token_embd.weight", "output.weight"):
            selected.add(name)
            continue
        m = BLK_RE.match(name)
        if not m:
            continue
        L = int(m.group(1))
        sub = m.group(2)
        if L not in layers:
            continue
        if scope == "moe":
            if "_exps." in sub or "exps.weight" in sub:
                selected.add(name)
        elif scope == "ffn":
            if sub.startswith("ffn_") and sub.endswith(".weight"):
                selected.add(name)
        elif scope == "attn":
            if sub.startswith("attn_") and sub.endswith(".weight"):
                selected.add(name)
        elif scope == "all":
            if sub.endswith(".weight"):
                selected.add(name)
    return selected


def cmd_list(_args):
    data = json.loads(PRESETS_PATH.read_text(encoding="utf-8"))
    print(f"\nMMAScout Built-In Bookend Presets ({PRESETS_PATH.name}):\n")
    for p in data["presets"]:
        layers_s = ",".join(map(str, p["layers"])) if p["layers"] else "full"
        print(f"  {p['id']:30s} [{p['format']:6s}] {p['base_quant']:8s} -> +{p['bookends_per_end']}L {p['bookend_quant']:5s} ({layers_s})  ~{p['est_size_gib']:.1f} GiB")
        print(f"      {p['name']}")
        print(f"      Verified: {p['verified']}\n")


def cmd_inspect(args):
    path = args.path
    if path.endswith(".basalt"):
        sys.path.insert(0, str(REPO_ROOT / "engines" / "cuda" / "tools"))
        from model_file import ModelFile
        m = ModelFile(path)
        meta = json.loads(m.read("meta"))
        kv = meta.get("gguf_kv", {})
        arch = kv.get("general.architecture", "unknown")
        n_layers = kv.get(f"{arch}.block_count") or kv.get("qwen4exp.block_count")
        print(f"\nBasalt Pack : {path} ({os.path.getsize(path) / 1024**3:.2f} GiB)")
        print(f"Architecture: {arch} | Sections: {len(m.names())}")
        if n_layers:
            rec = pick_bookend_layers(list(range(int(n_layers))), 2)
            print(f"Layers      : {n_layers} | Recommended 2L bookends: {','.join(map(str, rec))}")
        if "experts.layout" in m.names():
            lines = m.read("experts.layout").decode("utf-8", "replace").strip().splitlines()
            print(f"MoE layout  : {len(lines)} lines (first: {lines[0]} | last: {lines[-1]})")
        return

    _, info = read_gguf_header(path)
    an = analyze_gguf_layers(info["tensors"])
    arch = info["kv"].get("general.architecture", "unknown")
    print(f"\nGGUF Source : {path}")
    print(f"GGUF v{info['version']} | Arch: {arch} | Tensors: {len(info['tensors'])} | Align: {info['align']}")
    if an["is_moe"]:
        rec = pick_bookend_layers(an["moe_layers"], 2)
        print(f"Model Kind  : MoE ({len(an['moe_layers'])} MoE layers out of {len(an['all_layers'])} total blocks)")
        print(f"MoE Layers  : {an['moe_layers'][0]}..{an['moe_layers'][-1]}")
        print(f"Rec 2L Book.: {','.join(map(str, rec))} (scope=moe)")
    else:
        rec = pick_bookend_layers(an["all_layers"], 2)
        print(f"Model Kind  : Dense ({len(an['all_layers'])} transformer blocks)")
        print(f"Rec 2L Book.: {','.join(map(str, rec))} (scope=ffn or all)")
    sample_types = sorted({t for ts in an["layer_types"].values() for t in ts})
    print(f"Quant Types : {', '.join(sample_types)}\n")


def splice_gguf_core(
    base_path: str,
    donor_sources: list[str],
    out_path: Path,
    bookends: int,
    explicit_layers: list[int] | None,
    scope: str,
    upgrade_embed: bool,
    cache_dir: Path,
    workers: int = 16,
):
    t_all = time.time()
    if is_url(base_path):
        local_base = cache_dir / Path(base_path.split("?")[0]).name
        print(f"Downloading base GGUF -> {local_base}...", flush=True)
        download_parallel(base_path, local_base, workers=workers)
        base_path = str(local_base)

    print(f"1. Reading base GGUF header: {base_path}", flush=True)
    hdr_buf, base_info = read_gguf_header(base_path)
    arch = base_info["kv"].get("general.architecture", "")
    block_count = base_info["kv"].get(f"{arch}.block_count") if arch else None
    max_blocks = int(block_count) if isinstance(block_count, int) and block_count > 0 else None
    an = analyze_gguf_layers(base_info["tensors"], max_blocks=max_blocks)
    eff_scope = scope
    if eff_scope == "auto":
        eff_scope = "moe" if an["is_moe"] else "ffn"

    if explicit_layers is not None:
        chosen_layers = sorted(set(explicit_layers))
    else:
        pool = an["moe_layers"] if (eff_scope == "moe" and an["is_moe"]) else an["all_layers"]
        chosen_layers = pick_bookend_layers(pool, bookends)

    targets = select_target_tensors(base_info["tensors"], set(chosen_layers), eff_scope, upgrade_embed)
    if not targets:
        raise RuntimeError(f"No tensors matched layers={chosen_layers} scope={eff_scope}")
    print(
        f"   Selected {len(targets)} target tensor(s) across layers {chosen_layers} (scope={eff_scope}, embed={upgrade_embed})",
        flush=True,
    )

    print(f"2. Scanning {len(donor_sources)} donor source(s)...", flush=True)
    donor_map: dict[str, tuple[str, int, int, int, tuple[int, ...]]] = {}
    for dsrc in donor_sources:
        _, dinfo = read_gguf_header(dsrc)
        for t in dinfo["tensors"]:
            if t["name"] in targets:
                donor_map[t["name"]] = (dsrc, dinfo["data_off"] + t["offset"], t["nbytes"], t["type"], t["dims"])

    missing = targets - set(donor_map.keys())
    if missing:
        raise RuntimeError(f"Donor missing {len(missing)} tensor(s): {sorted(missing)[:6]}")

    donor_bytes = sum(v[2] for v in donor_map.values())
    print(f"   Matched all {len(donor_map)} donor tensors ({donor_bytes / 1024**3:.2f} GiB).", flush=True)

    # Fetch remote donor tensor slices into cache_dir
    resolved_donors: dict[str, tuple[str, int, int, int, tuple[int, ...]]] = {}
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name in sorted(donor_map.keys()):
        dsrc, abs_off, nbytes, dtype, ddims = donor_map[name]
        if is_url(dsrc):
            safe = name.replace("/", "_").replace("\\", "_")
            cpath = cache_dir / f"{safe}.t{dtype}.bin"
            download_parallel(dsrc, cpath, workers=workers, start=abs_off, length=nbytes)
            resolved_donors[name] = (str(cpath), 0, nbytes, dtype, ddims)
        else:
            resolved_donors[name] = (dsrc, abs_off, nbytes, dtype, ddims)

    # Build new GGUF tensor table
    align = base_info["align"]
    src_data_off = base_info["data_off"]
    new_meta = bytearray()
    cur_off = 0
    plan = []
    for t in base_info["tensors"]:
        name = t["name"]
        dims = t["dims"]
        if name in resolved_donors:
            dpath, doff, nbytes, new_type, ddims = resolved_donors[name]
            if dims != ddims:
                raise RuntimeError(f"Shape mismatch for {name}: base {dims} vs donor {ddims}")
            src_spec = ("donor", dpath, doff, nbytes)
        else:
            new_type = t["type"]
            nbytes = t["nbytes"]
            src_spec = ("base", base_path, src_data_off + t["offset"], nbytes)

        cur_off = ((cur_off + align - 1) // align) * align
        plan.append((cur_off, src_spec))

        nb = name.encode("utf-8")
        new_meta += struct.pack("<Q", len(nb)) + nb
        new_meta += struct.pack("<I", len(dims))
        for d in dims:
            new_meta += struct.pack("<Q", d)
        new_meta += struct.pack("<IQ", new_type, cur_off)
        cur_off += nbytes

    header_bytes = hdr_buf[: base_info["kv_end"]] + bytes(new_meta)
    pad = ((len(header_bytes) + align - 1) // align) * align - len(header_bytes)
    total_out = len(header_bytes) + pad + cur_off
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"3. Writing spliced GGUF -> {out_path} ({total_out / 1024**3:.2f} GiB)...", flush=True)

    copy_buf = 64 * 1024 * 1024
    tmp_out = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(base_path, "rb") as fbase, open(tmp_out, "wb") as fout:
        fout.write(header_bytes)
        if pad:
            fout.write(b"\x00" * pad)
        written = 0
        for rel_off, (kind, path, off, nbytes) in plan:
            if rel_off > written:
                fout.write(b"\x00" * (rel_off - written))
                written = rel_off
            if kind == "base":
                fbase.seek(off)
                rem = nbytes
                while rem > 0:
                    b = fbase.read(min(copy_buf, rem))
                    fout.write(b)
                    rem -= len(b)
            else:
                with open(path, "rb") as fd:
                    fd.seek(off)
                    rem = nbytes
                    while rem > 0:
                        b = fd.read(min(copy_buf, rem))
                        fout.write(b)
                        rem -= len(b)
            written += nbytes
    os.replace(tmp_out, out_path)
    print(f"DONE in {time.time() - t_all:.1f}s -> {out_path}", flush=True)


SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def expand_gguf_shards(sources: list[str]) -> list[str]:
    """Expand any single -0000X-of-0000N.gguf shard (URL or local path) into all 1..N sibling shards."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in sources:
        s = normalize_url(raw) if is_url(raw) else raw.strip()
        if not s:
            continue
        base_part, q_part = (s.split("?", 1)[0], "?" + s.split("?", 1)[1]) if "?" in s else (s, "")
        m = SHARD_RE.match(base_part)
        if m:
            prefix, _idx, total_s = m.group(1), int(m.group(2)), m.group(3)
            total = int(total_s)
            if 1 < total <= 64:
                for i in range(1, total + 1):
                    cand = f"{prefix}-{i:05d}-of-{total:05d}.gguf{q_part}"
                    if cand not in seen:
                        seen.add(cand)
                        out.append(cand)
                continue
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _shard_out_path(out_p: Path, idx: int, total: int) -> Path:
    """Turn an output path into <stem>-0000i-of-0000N.gguf (stripping any existing shard suffix)."""
    name = out_p.name
    m = SHARD_RE.match(name)
    if m:
        stem = m.group(1)
    elif name.lower().endswith(".gguf"):
        stem = name[:-5]
    else:
        stem = name
    return out_p.parent / f"{stem}-{idx:05d}-of-{total:05d}.gguf"


def cmd_splice_gguf(args):
    raw_donors = [d.strip() for d in args.donor.split(",") if d.strip()]
    donors = expand_gguf_shards(raw_donors)
    raw_bases = [b.strip() for b in args.base.split(",") if b.strip()]
    bases = expand_gguf_shards(raw_bases)
    if not bases:
        raise RuntimeError("No base GGUF specified.")
    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()] if args.layers else None

    out_p = Path(args.out)
    first_name = Path(bases[0].split("?")[0]).name
    m_first = SHARD_RE.match(first_name)
    base_stem = m_first.group(1) if m_first else Path(first_name).stem
    if out_p.exists() and out_p.is_dir():
        out_p = out_p / f"{base_stem}-MMAScout-{args.bookends}L.gguf"
    cache_dir = Path(args.cache_dir) if args.cache_dir else out_p.parent / ".mmascout_cache"

    if len(bases) == 1:
        splice_gguf_core(
            base_path=bases[0],
            donor_sources=donors,
            out_path=out_p,
            bookends=args.bookends,
            explicit_layers=layers,
            scope=args.scope,
            upgrade_embed=args.upgrade_embed,
            cache_dir=cache_dir,
            workers=args.workers,
        )
        return

    # Multi-shard GGUF base: compute global layer pool across all shards, then splice each shard!
    import shutil
    print(f"Detected {len(bases)}-shard split GGUF base -> computing global bookends across all shards...", flush=True)
    local_bases: list[str] = []
    all_tensors: list[dict] = []
    shard_tensor_sets: list[set[str]] = []
    max_blocks: int | None = None
    for idx, bsrc in enumerate(bases, 1):
        if is_url(bsrc):
            local_b = cache_dir / Path(bsrc.split("?")[0]).name
            print(f"  [Base shard {idx}/{len(bases)}] Downloading -> {local_b}...", flush=True)
            download_parallel(bsrc, local_b, workers=args.workers)
            bsrc_local = str(local_b)
        else:
            bsrc_local = bsrc
        local_bases.append(bsrc_local)
        _, binfo = read_gguf_header(bsrc_local)
        if max_blocks is None:
            arch = binfo["kv"].get("general.architecture", "")
            bc = binfo["kv"].get(f"{arch}.block_count") if arch else None
            if isinstance(bc, int) and bc > 0:
                max_blocks = bc
        all_tensors.extend(binfo["tensors"])
        shard_tensor_sets.append({t["name"] for t in binfo["tensors"]})

    an = analyze_gguf_layers(all_tensors, max_blocks=max_blocks)
    eff_scope = args.scope
    if eff_scope == "auto":
        eff_scope = "moe" if an["is_moe"] else "ffn"
    if layers is not None:
        chosen_layers = sorted(set(layers))
    else:
        pool = an["moe_layers"] if (eff_scope == "moe" and an["is_moe"]) else an["all_layers"]
        chosen_layers = pick_bookend_layers(pool, args.bookends)

    global_targets = select_target_tensors(all_tensors, set(chosen_layers), eff_scope, args.upgrade_embed)
    print(
        f"Global bookend layers across {len(bases)} shards: {chosen_layers} ({len(global_targets)} target tensors)",
        flush=True,
    )

    out_paths: list[Path] = []
    for idx, (b_local, tset) in enumerate(zip(local_bases, shard_tensor_sets), 1):
        shard_out = _shard_out_path(out_p, idx, len(bases))
        out_paths.append(shard_out)
        shard_targets = global_targets & tset
        if not shard_targets:
            print(f"\n=== Shard {idx}/{len(bases)}: no bookend tensors -> copying unchanged to {shard_out.name} ===", flush=True)
            shard_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(b_local, shard_out)
        else:
            shard_layers = sorted({
                int(m.group(1))
                for name in shard_targets
                if (m := BLK_RE.match(name))
            })
            shard_embed = args.upgrade_embed and bool(shard_targets & {"token_embd.weight", "output.weight"})
            print(f"\n=== Shard {idx}/{len(bases)}: splicing layers {shard_layers} ({len(shard_targets)} tensors) -> {shard_out.name} ===", flush=True)
            splice_gguf_core(
                base_path=b_local,
                donor_sources=donors,
                out_path=shard_out,
                bookends=args.bookends,
                explicit_layers=shard_layers,
                scope=eff_scope,
                upgrade_embed=shard_embed,
                cache_dir=cache_dir,
                workers=args.workers,
            )
    print(f"\nALL {len(bases)} SHARDS READY! Load shard 1 in llama-server:\n  {out_paths[0]}", flush=True)


def cmd_splice_basalt(args):
    sys.path.insert(0, str(REPO_ROOT / "engines" / "cuda" / "tools"))
    from model_file import ModelFile

    if args.layers:
        layer_spec = args.layers
    else:
        m = ModelFile(args.base)
        meta = json.loads(m.read("meta"))
        kv = meta.get("gguf_kv", {})
        arch = kv.get("general.architecture", "qwen4exp")
        n_layers = int(kv.get(f"{arch}.block_count") or kv.get("qwen4exp.block_count"))
        layers = pick_bookend_layers(list(range(n_layers)), args.bookends)
        layer_spec = ",".join(map(str, layers))

    cmd = [
        sys.executable,
        str(CONVERT_PY),
        "--splice", args.base,
        "--experts-mxfp8", layer_spec,
        "--checkpoint", args.checkpoint,
        "--out", args.out,
        "--workers", str(args.workers),
    ]
    if args.force:
        cmd.append("--force")
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    if args.register:
        register_model(Path(args.register), Path(args.out), args.alias or Path(args.out).stem.lower(), args.max_context, args.max_running, args.kv)


def register_model(cfg_path: Path, model_path: Path, alias: str, max_ctx: int, max_running: int, kv: str):
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    models = cfg.setdefault("models", [])
    models = [m for m in models if m.get("alias") != alias]
    models.append({
        "model": str(model_path.resolve()),
        "alias": alias,
        "max-context": max_ctx,
        "max-running": max_running,
        "kv": kv,
    })
    cfg["models"] = models
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"Registered '{alias}' in {cfg_path}", flush=True)


def cmd_build(args):
    data = json.loads(PRESETS_PATH.read_text(encoding="utf-8"))
    preset = next((p for p in data["presets"] if p["id"] == args.preset), None)
    if not preset:
        raise SystemExit(f"Unknown preset '{args.preset}'. Run 'list' to see available presets.")

    out_path = Path(args.out)
    if preset.get("prebuilt_hf") and not args.from_scratch:
        hf = preset["prebuilt_hf"]
        url = f"https://huggingface.co/{hf['repo']}/resolve/main/{hf['path']}"
        print(f"Downloading prebuilt preset '{preset['id']}' from {hf['repo']}...", flush=True)
        download_parallel(url, out_path, workers=args.workers)
    elif preset["format"] == "gguf":
        b = preset["build"]
        cache_dir = out_path.parent / ".mmascout_cache"
        splice_gguf_core(
            base_path=args.base or b["base_url"],
            donor_sources=b["donor_urls"],
            out_path=out_path,
            bookends=preset["bookends_per_end"],
            explicit_layers=preset["layers"],
            scope=preset.get("scope", "moe"),
            upgrade_embed=False,
            cache_dir=cache_dir,
            workers=args.workers,
        )
    else:
        if not args.base or not args.checkpoint:
            raise SystemExit("Building a .basalt preset from scratch requires --base BASE.basalt and --checkpoint BF16_DIR (or omit --from-scratch to download prebuilt).")
        ns = argparse.Namespace(
            base=args.base,
            checkpoint=args.checkpoint,
            out=str(out_path),
            bookends=preset["bookends_per_end"],
            layers=",".join(map(str, preset["layers"])),
            workers=args.workers,
            force=args.force,
            register=None,
            alias=None,
            max_context=262144,
            max_running=4,
            kv="nvfp4",
        )
        cmd_splice_basalt(ns)

    if args.register and preset["format"] == "basalt":
        sd = preset.get("serve_defaults", {})
        register_model(
            Path(args.register),
            out_path,
            args.alias or preset["id"],
            sd.get("max_context", 262144),
            sd.get("max_running", 4),
            sd.get("kv", "nvfp4"),
        )


def main():
    ap = argparse.ArgumentParser(description="MMAScout Unified Bookend & Quant-Mix Packager")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List built-in verified low-quant + bookend presets")

    p_ins = sub.add_parser("inspect", help="Inspect a .gguf or .basalt model and recommend bookend layers")
    p_ins.add_argument("path", help="Local path or HTTP URL (.gguf) / local path (.basalt)")

    p_gg = sub.add_parser("splice-gguf", help="Splice high-quant bookends from a donor GGUF (local or HF URL) into a low-quant base GGUF")
    p_gg.add_argument("--base", required=True, help="Base low-quant GGUF (local path or HTTP URL)")
    p_gg.add_argument("--donor", required=True, help="High-quant donor GGUF(s), comma-separated local paths or HF URLs")
    p_gg.add_argument("--out", required=True, help="Output spliced GGUF path")
    p_gg.add_argument("--bookends", type=int, default=2, help="Bookend layers per end (default: 2)")
    p_gg.add_argument("--layers", default=None, help="Explicit comma-separated layer indices (overrides --bookends)")
    p_gg.add_argument("--scope", choices=("auto", "moe", "ffn", "attn", "all"), default="auto", help="Which tensors to upgrade per bookend layer")
    p_gg.add_argument("--upgrade-embed", action="store_true", help="Also upgrade token_embd.weight and output.weight from donor")
    p_gg.add_argument("--cache-dir", default=None, help="Optional directory for cached remote donor slices")
    p_gg.add_argument("--workers", type=int, default=16, help="Parallel HTTP download workers")

    p_bs = sub.add_parser("splice-basalt", help="Splice MXFP8 bookend layers from a BF16 checkpoint into a .basalt pack")
    p_bs.add_argument("--base", required=True, help="Base .basalt pack (NVFP4, UD-IQ1_S, etc.)")
    p_bs.add_argument("--checkpoint", required=True, help="BF16 safetensors directory (full or bookend-only shards)")
    p_bs.add_argument("--out", required=True, help="Output spliced .basalt path")
    p_bs.add_argument("--bookends", type=int, default=2, help="Bookend layers per end (default: 2)")
    p_bs.add_argument("--layers", default=None, help="Explicit comma-separated layer indices")
    p_bs.add_argument("--workers", type=int, default=16)
    p_bs.add_argument("--force", action="store_true")
    p_bs.add_argument("--register", default=None, help="Optional radisalt-serve.json path to auto-register the new pack")
    p_bs.add_argument("--alias", default=None)
    p_bs.add_argument("--max-context", type=int, default=262144)
    p_bs.add_argument("--max-running", type=int, default=4)
    p_bs.add_argument("--kv", default="nvfp4")

    p_bld = sub.add_parser("build", help="Build or fetch a preset from models/bookend_presets.json")
    p_bld.add_argument("--preset", required=True, help="Preset ID (run 'list' to see all)")
    p_bld.add_argument("--out", required=True, help="Output file path")
    p_bld.add_argument("--base", default=None, help="Optional local base file override")
    p_bld.add_argument("--checkpoint", default=None, help="BF16 checkpoint dir (for .basalt --from-scratch)")
    p_bld.add_argument("--from-scratch", action="store_true", help="Splice locally instead of downloading prebuilt")
    p_bld.add_argument("--register", default=None, help="Optional radisalt-serve.json to register .basalt preset")
    p_bld.add_argument("--alias", default=None)
    p_bld.add_argument("--workers", type=int, default=16)
    p_bld.add_argument("--force", action="store_true")

    args = ap.parse_args()
    {"list": cmd_list, "inspect": cmd_inspect, "splice-gguf": cmd_splice_gguf, "splice-basalt": cmd_splice_basalt, "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    main()
