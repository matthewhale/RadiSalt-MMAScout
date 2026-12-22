"""Splice 2L MXFP4 bookend MoE layers (blk.3, blk.4, blk.36, blk.37) from
Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GGUF MXFP4_MOE shards directly into
NemoChonk-Nano-95B-A7B-Preview-IQ1_S.gguf via 16-thread HTTP Range requests.

Saves ~43 GiB of download + disk vs downloading the full 50 GiB MXFP4_MOE GGUF.
"""
from __future__ import annotations

import os
import struct
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

IQ1S_PATH = r"E:\Models\gguf\NemoChonk-Nano-95B-A7B-Preview\NemoChonk-Nano-95B-A7B-Preview-IQ1_S.gguf"
OUT_PATH = r"E:\Models\gguf\NemoChonk-Nano-95B-A7B-Preview\NemoChonk-Nano-95B-A7B-Preview-IQ1_S-MXFP4-2L.gguf"
CACHE_DIR = r"E:\Models\gguf\NemoChonk-Nano-95B-A7B-Preview\mxfp4_2l_bookend_cache"

BOOKEND_LAYERS = {3, 4, 36, 37}
TARGET_TENSORS = {
    f"blk.{L}.{proj}.weight"
    for L in BOOKEND_LAYERS
    for proj in ("ffn_down_exps", "ffn_up_exps")
}

SHARDS = [
    (
        "https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/main/"
        "MXFP4_MOE/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf",
        20_000_000,
    ),
    (
        "https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/main/"
        "MXFP4_MOE/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00002-of-00002.gguf",
        1_000_000,
    ),
]

# ggml_type -> (block_size, type_size_bytes)
GGML_TYPE_INFO = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 110), # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
    39: (32, 17),   # MXFP4
}


def tensor_nbytes(dims: tuple[int, ...], ggml_t: int) -> int:
    ne = 1
    for d in dims:
        ne *= d
    bs, ts = GGML_TYPE_INFO[ggml_t]
    assert ne % bs == 0, f"ne={ne} not divisible by block_size={bs} for type={ggml_t}"
    return (ne // bs) * ts


def parse_gguf_header(data: bytes):
    pos = 0
    magic, ver, n_tensors, n_kv = struct.unpack_from("<4sIQQ", data, pos)
    assert magic == b"GGUF", f"bad magic {magic!r}"
    pos += 24

    def rstr():
        nonlocal pos
        n = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
        s = data[pos : pos + n].decode("utf-8", "replace")
        pos += n
        return s

    def skip_val(t):
        nonlocal pos
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t in sizes:
            pos += sizes[t]
        elif t == 8:
            rstr()
        elif t == 9:
            et, ln = struct.unpack_from("<IQ", data, pos)
            pos += 12
            if et in sizes:
                pos += sizes[et] * ln
            else:
                for _ in range(ln):
                    skip_val(et)
        else:
            raise ValueError(f"unknown kv type {t}")

    align = 32
    for _ in range(n_kv):
        k = rstr()
        t = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        if k == "general.alignment" and t == 4:
            align = struct.unpack_from("<I", data, pos)[0]
            pos += 4
        else:
            skip_val(t)

    kv_end = pos
    tensors = []
    for _ in range(n_tensors):
        name_pos = pos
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
            "offset": off,
            "nbytes": tensor_nbytes(dims, ggml_t),
            "meta_pos": name_pos,
        })

    data_off = ((pos + align - 1) // align) * align
    return ver, align, kv_end, pos, data_off, tensors


def download_range_parallel(url: str, start: int, length: int, out_file: str, workers: int = 16):
    if os.path.exists(out_file) and os.path.getsize(out_file) == length:
        print(f"  [cache hit] {os.path.basename(out_file)} ({length/1024**2:.1f} MiB)", flush=True)
        return
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req) as resp:
        final_url = resp.geturl()

    chunk = 8 * 1024 * 1024  # 8 MiB
    with open(out_file + ".tmp", "wb") as f:
        f.truncate(length)

    done = 0
    lock = threading.Lock()
    t0 = time.time()

    def fetch(rel_s: int, rel_e: int):
        nonlocal done
        abs_s = start + rel_s
        abs_e = start + rel_e
        for attempt in range(5):
            try:
                r = urllib.request.Request(final_url, headers={"Range": f"bytes={abs_s}-{abs_e}"})
                with urllib.request.urlopen(r, timeout=60) as resp:
                    buf = resp.read()
                if len(buf) != (rel_e - rel_s + 1):
                    raise IOError(f"short read {len(buf)}")
                with open(out_file + ".tmp", "r+b") as f:
                    f.seek(rel_s)
                    f.write(buf)
                with lock:
                    done += len(buf)
                return
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))

    ranges = [(s, min(s + chunk - 1, length - 1)) for s in range(0, length, chunk)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(lambda se: fetch(*se), ranges))

    os.replace(out_file + ".tmp", out_file)
    dt = max(time.time() - t0, 0.1)
    print(f"  [fetched] {os.path.basename(out_file)} ({length/1024**2:.1f} MiB in {dt:.1f}s = {length/1024**2/dt:.1f} MB/s)", flush=True)


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    t_all = time.time()

    print("1. Locating 8 MXFP4 bookend tensors in remote HF shards...", flush=True)
    remote_found = {}
    for url, nb in SHARDS:
        req = urllib.request.Request(url, headers={"Range": f"bytes=0-{nb-1}"})
        hdr = urllib.request.urlopen(req).read()
        _, _, _, _, data_off, tensors = parse_gguf_header(hdr)
        for t in tensors:
            if t["name"] in TARGET_TENSORS:
                assert t["type"] == 39, f"expected MXFP4(39), got {t['type']} for {t['name']}"
                remote_found[t["name"]] = (url, data_off + t["offset"], t["nbytes"], t["dims"])

    missing = TARGET_TENSORS - set(remote_found.keys())
    assert not missing, f"Missing target tensors: {missing}"
    print(f"   Found all {len(remote_found)} MXFP4 tensors ({sum(v[2] for v in remote_found.values())/1024**3:.2f} GiB total).", flush=True)

    print("2. Downloading 8 MXFP4 bookend tensors (16-thread HTTP Range)...", flush=True)
    for name in sorted(remote_found.keys()):
        url, abs_off, nbytes, _ = remote_found[name]
        cache_path = os.path.join(CACHE_DIR, f"{name}.mxfp4.bin")
        download_range_parallel(url, abs_off, nbytes, cache_path, workers=16)

    print("3. Reading local IQ1_S GGUF header...", flush=True)
    with open(IQ1S_PATH, "rb") as f:
        hdr_buf = f.read(25_000_000)
    ver, align, kv_end, meta_end, src_data_off, src_tensors = parse_gguf_header(hdr_buf)
    print(f"   GGUF v{ver}, align={align}, {len(src_tensors)} tensors, data_off={src_data_off}", flush=True)

    # Rebuild tensor metadata table with updated types (39) and aligned offsets
    new_meta = bytearray()
    cur_off = 0
    plan = []
    replaced = 0
    for t in src_tensors:
        name = t["name"]
        dims = t["dims"]
        if name in remote_found:
            _, _, nbytes, rdims = remote_found[name]
            assert dims == rdims, f"dim mismatch for {name}: {dims} vs {rdims}"
            new_type = 39
            src_kind = ("cache", os.path.join(CACHE_DIR, f"{name}.mxfp4.bin"), 0, nbytes)
            replaced += 1
        else:
            new_type = t["type"]
            nbytes = t["nbytes"]
            src_kind = ("iq1s", IQ1S_PATH, src_data_off + t["offset"], nbytes)

        cur_off = ((cur_off + align - 1) // align) * align
        plan.append((cur_off, src_kind))

        nb = name.encode("utf-8")
        new_meta += struct.pack("<Q", len(nb)) + nb
        new_meta += struct.pack("<I", len(dims))
        for d in dims:
            new_meta += struct.pack("<Q", d)
        new_meta += struct.pack("<IQ", new_type, cur_off)
        cur_off += nbytes

    assert replaced == len(TARGET_TENSORS), f"replaced {replaced} != {len(TARGET_TENSORS)}"
    header_bytes = hdr_buf[:kv_end] + bytes(new_meta)
    pad = ((len(header_bytes) + align - 1) // align) * align - len(header_bytes)
    dst_data_off = len(header_bytes) + pad
    total_out = dst_data_off + cur_off
    print(f"4. Writing spliced GGUF -> {OUT_PATH} ({total_out/1024**3:.2f} GiB)...", flush=True)

    COPY_BUF = 64 * 1024 * 1024
    with open(IQ1S_PATH, "rb") as fin, open(OUT_PATH + ".tmp", "wb") as fout:
        fout.write(header_bytes)
        if pad:
            fout.write(b"\x00" * pad)
        written_rel = 0
        for rel_off, (kind, path, off, nbytes) in plan:
            if rel_off > written_rel:
                fout.write(b"\x00" * (rel_off - written_rel))
                written_rel = rel_off
            if kind == "iq1s":
                fin.seek(off)
                rem = nbytes
                while rem > 0:
                    b = fin.read(min(COPY_BUF, rem))
                    fout.write(b)
                    rem -= len(b)
            else:
                with open(path, "rb") as fc:
                    rem = nbytes
                    while rem > 0:
                        b = fc.read(min(COPY_BUF, rem))
                        fout.write(b)
                        rem -= len(b)
            written_rel += nbytes

    os.replace(OUT_PATH + ".tmp", OUT_PATH)
    print(f"DONE! Spliced 2L MXFP4 bookends in {(time.time()-t_all):.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
