"""Splice UD-IQ2_XXS middle MoE layers from GGUF into Mistral-5-Nano-Preview-MXFP4.basalt,
keeping 2L bookend MoE layers (0, 1, 26, 27) and MTP (28) in native MXFP4.

Produces a ~33 GB native .basalt pack for RadiSalt CUDA (basalt.exe mistral5).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

BASALT_TOOLS = Path(r"E:\Projects\InferenceWork\basalt-latest\tools")
if str(BASALT_TOOLS) not in sys.path:
    sys.path.insert(0, str(BASALT_TOOLS))

from gguf_reader import GGUFFile  # noqa: E402
from model_file import ModelFile, ModelWriter, COPY_CHUNK  # noqa: E402

# (qk, type_size) for ggml types used in NemoChonk UD-IQ2_XXS + MXFP4
GGML_BLOCK = {
    16: (256, 66),   # IQ2_XXS
    17: (256, 74),   # IQ2_XS
    18: (256, 98),   # IQ3_XXS
    19: (256, 50),   # IQ1_S
    20: (32, 18),    # IQ4_NL
    21: (256, 110),  # IQ3_S
    22: (256, 82),   # IQ2_S
    23: (256, 136),  # IQ4_XS
    29: (256, 56),   # IQ1_M
    39: (32, 17),    # MXFP4
}


def row_bytes(type_id: int, n_cols: int) -> int:
    qk, ts = GGML_BLOCK[type_id]
    assert n_cols % qk == 0, f"n_cols={n_cols} not divisible by qk={qk} for type {type_id}"
    return (n_cols // qk) * ts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=r"E:\Models\basalt\Mistral-5-Nano-Preview-MXFP4.basalt")
    ap.add_argument("--gguf", default=r"E:\Models\gguf\NemoChonk-Nano-95B-A7B-Preview\NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-MXFP4-2L-MMAScout.gguf")
    ap.add_argument("--out", default=r"E:\Models\basalt\Mistral-5-Nano-Preview-UD-IQ2_XXS-2L-MXFP4-MMAScout.basalt")
    ap.add_argument("--keep-mxfp4", default="0,1,26,27,28", help="MoE layer indices to keep in native MXFP4")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists() and not args.force:
        raise SystemExit(f"Output exists: {out} (use --force)")

    keep_mxfp4 = {int(x.strip()) for x in args.keep_mxfp4.split(",") if x.strip()}

    mf = ModelFile(args.base)
    meta = json.loads(mf.read("meta").decode("utf-8"))
    kv = meta["gguf_kv"]
    n_expert = int(kv["mistral5.expert_count"])          # 512
    n_latent = int(kv["mistral5.expert_latent_length"])  # 768
    n_ff = int(kv["mistral5.expert_feed_forward_length"])  # 4096

    # Parse base experts.layout
    base_layers: dict[int, tuple[int, int, int, int]] = {}
    for raw in mf.read("experts.layout").decode("utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        l, gu, dt, off, by = map(int, line.split()[:5])
        base_layers[l] = (gu, dt, off, by)
    n_total_layers = len(base_layers)  # 29 (28 MoE + 1 MTP)

    # Parse GGUF MoE expert tensors in layer order
    g = GGUFFile(args.gguf)
    up_list = sorted([t for t in g.tensors if t.name.endswith(".ffn_up_exps.weight")], key=lambda t: int(t.name.split(".")[1]))
    dn_list = sorted([t for t in g.tensors if t.name.endswith(".ffn_down_exps.weight")], key=lambda t: int(t.name.split(".")[1]))
    assert len(up_list) == len(dn_list) == 28, f"Expected 28 MoE layers in GGUF, got {len(up_list)}"

    base_exp_file, base_exp_off, _ = mf.at("experts")

    # Build layout plan
    layout_lines: list[str] = []
    plan: list[tuple[int, str, int, int, int, int]] = []  # (l, mode, gu_t, d_t, blob_bytes, layer_total)
    cursor = 0
    for l in range(n_total_layers):
        if l in keep_mxfp4 or l >= len(up_list):
            gu_t, d_t, _, blob_b = base_layers[l]
            layer_tot = blob_b * n_expert
            plan.append((l, "MXFP4", gu_t, d_t, blob_b, layer_tot))
        else:
            ut, dt = up_list[l], dn_list[l]
            gu_t, d_t = ut.type_id, dt.type_id
            up_b = n_ff * row_bytes(gu_t, n_latent)
            dn_b = n_latent * row_bytes(d_t, n_ff)
            blob_b = up_b + dn_b
            layer_tot = blob_b * n_expert
            plan.append((l, "GGUF", gu_t, d_t, blob_b, layer_tot))
        layout_lines.append(f"{l} {gu_t} {d_t} {cursor} {blob_b}")
        cursor += layer_tot

    header = f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {n_expert}, total {cursor}; blob [up | down], no gate)"
    new_layout = ("\n".join([header] + layout_lines) + "\n").encode("utf-8")
    print(f"Planned experts: {cursor/1e9:.2f} GB (down from 49.63 GB) | keep MXFP4: {sorted(keep_mxfp4)}", flush=True)

    meta["name"] = "Mistral-5-Nano-Preview-UD-IQ2_XXS-2L-MXFP4-MMAScout"
    meta["mmascout_bookend"] = {
        "base": os.path.basename(args.base),
        "iq_source": os.path.basename(args.gguf),
        "mxfp4_moe_layers": sorted(keep_mxfp4),
    }
    new_meta = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    def stream_experts():
        t0 = time.time()
        done = 0
        with open(base_exp_file, "rb") as fb, open(args.gguf, "rb") as fg:
            for l, mode, gu_t, d_t, blob_b, layer_tot in plan:
                if mode == "MXFP4":
                    _, _, off, _ = base_layers[l]
                    fb.seek(base_exp_off + off)
                    left = layer_tot
                    while left > 0:
                        buf = fb.read(min(COPY_CHUNK, left))
                        if not buf:
                            raise IOError(f"short read base layer {l}")
                        left -= len(buf)
                        done += len(buf)
                        yield buf
                else:
                    ut, dt = up_list[l], dn_list[l]
                    up_b = n_ff * row_bytes(gu_t, n_latent)
                    dn_b = n_latent * row_bytes(d_t, n_ff)
                    fg.seek(g.data_start + ut.offset)
                    up_all = fg.read(up_b * n_expert)
                    fg.seek(g.data_start + dt.offset)
                    dn_all = fg.read(dn_b * n_expert)
                    assert len(up_all) == up_b * n_expert and len(dn_all) == dn_b * n_expert
                    out_buf = bytearray(layer_tot)
                    for e in range(n_expert):
                        dst0 = e * blob_b
                        out_buf[dst0 : dst0 + up_b] = up_all[e * up_b : (e + 1) * up_b]
                        out_buf[dst0 + up_b : dst0 + blob_b] = dn_all[e * dn_b : (e + 1) * dn_b]
                    mv = memoryview(out_buf)
                    for pos in range(0, layer_tot, COPY_CHUNK):
                        chunk = bytes(mv[pos : pos + COPY_CHUNK])
                        done += len(chunk)
                        yield chunk
                dt_s = max(time.time() - t0, 1e-6)
                print(
                    f"  [experts] moe[{l:2d}] {mode:<5s} ({gu_t:2d},{d_t:2d}) {layer_tot/1e9:5.2f} GB | "
                    f"{done/1e9:5.2f}/{cursor/1e9:5.2f} GB ({done/cursor*100:5.1f}%) @ {done/1e6/dt_s:6.0f} MB/s",
                    flush=True,
                )

    tmp = str(out) + ".part"
    t0 = time.time()
    w = ModelWriter(tmp)
    try:
        for name in mf.names():
            if name == "experts":
                written = w.add_chunks("experts", stream_experts())
                assert written == cursor, f"{written} != {cursor}"
            elif name == "experts.layout":
                w.add_bytes("experts.layout", new_layout)
            elif name == "meta":
                w.add_bytes("meta", new_meta)
            else:
                sf, so, ss = mf.at(name)
                print(f"[copy ] {name:<30s} ({ss/1e9:5.2f} GB)", flush=True)
                w.add_file(name, sf, so, ss)
        w.close()
    except BaseException:
        try:
            w.f.close()
        except Exception:
            pass
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

    if out.exists():
        out.unlink()
    os.replace(tmp, str(out))
    print(f"DONE: {out} ({out.stat().st_size/1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
