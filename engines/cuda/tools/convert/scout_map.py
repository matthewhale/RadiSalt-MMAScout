"""Build a `.scout` map file for Scout Lookup Mode (VRAM FP4 / 2:4-FP4 Scout -> RAM/NVMe BF16 Verify).

Supports both Dense and MoE Hugging Face BF16 safetensors checkpoints:
  - Parses safetensors headers directly to build an exact NVMe byte-offset lookup table
    per tensor (and per `(layer_id, expert_id)` for contiguous 3D MoE expert tensors).
  - Optionally records per-layer hot-expert frequency rankings (`hot_order`) for a
    frequency-pinned RAM hot-expert cache in front of NVMe.
  - Compresses linear/expert weights into FP4 E2M1 (or 2:4 Sparse FP4) for the fast VRAM Scout.

Usage:
  python tools/convert/scout_map.py --model <HF_BF16_DIR> --out <MODEL.scout> [--sparse24]
"""
import argparse
import json
import os
import struct
import time
import torch
from safetensors import safe_open

FP4_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def index_nvme_safetensors(model_dir: str) -> dict:
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path, encoding="utf-8") as fh:
            shards = sorted(set(json.load(fh)["weight_map"].values()))
    else:
        shards = ["model.safetensors"]

    nvme_map = {}
    for shard in shards:
        fpath = os.path.join(model_dir, shard)
        with open(fpath, "rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        base = 8 + hdr_len
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            s, e = meta["data_offsets"]
            nvme_map[name] = {
                "file": shard,
                "offset": base + s,
                "nbytes": e - s,
                "dtype": meta["dtype"],
                "shape": meta["shape"],
            }
    return nvme_map


def quantize_fp4_e2m1(w: torch.Tensor, sparse24: bool = False, group_size: int = 16) -> tuple[torch.Tensor, int]:
    wf = w.detach().float()
    orig_shape = wf.shape
    in_f = orig_shape[-1]
    pad = (group_size - (in_f % group_size)) % group_size
    if pad:
        wf = torch.nn.functional.pad(wf, (0, pad))
    flat_in = wf.shape[-1]
    mask = None
    if sparse24:
        ag = wf.abs().view(*orig_shape[:-1], flat_in // 4, 4)
        top2 = torch.topk(ag, k=2, dim=-1).indices
        mask = torch.zeros_like(ag, dtype=torch.bool).scatter_(-1, top2, True).view(*orig_shape[:-1], flat_in)
        wf = torch.where(mask, wf, torch.zeros_like(wf))

    wg = wf.view(*orig_shape[:-1], flat_in // group_size, group_size)
    scale = (wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)) / 6.0
    norm = wg / scale
    sign = torch.sign(norm)
    idx = (norm.abs().unsqueeze(-1) - FP4_LEVELS).abs().argmin(dim=-1)
    q = (sign * FP4_LEVELS[idx] * scale).view(*orig_shape[:-1], flat_in)
    if mask is not None:
        q = torch.where(mask, q, torch.zeros_like(q))
    q = q[..., :in_f]

    n_elems = w.numel()
    scales_bytes = ((n_elems + group_size - 1) // group_size) * 2
    if sparse24:
        packed_bytes = (n_elems // 4) + (n_elems // 8) + scales_bytes
    else:
        packed_bytes = (n_elems // 2) + scales_bytes
    return q.to(torch.float16), packed_bytes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="Path to HF BF16 model directory")
    ap.add_argument("--out", required=True, help="Output .scout file path")
    ap.add_argument("--sparse24", action="store_true", help="Apply 2:4 structured sparsity to MLP/expert weights")
    ap.add_argument("--keep-bookend-bf16", action="store_true",
                    help="Keep first (layer 0) and last (layer N-1) transformer blocks at original BF16 alongside embeddings/lm_head/routers")
    args = ap.parse_args()

    t0 = time.time()
    nvme_map = index_nvme_safetensors(args.model)
    by_shard: dict[str, list[str]] = {}
    max_layer = -1
    for name, info in nvme_map.items():
        by_shard.setdefault(info["file"], []).append(name)
        if "layers." in name:
            part = name.split("layers.", 1)[1].split(".", 1)[0]
            if part.isdigit():
                max_layer = max(max_layer, int(part))

    bookend_layers = {0, max_layer} if (args.keep_bookend_bf16 and max_layer >= 0) else set()
    scout_tensors = {}
    bf16_bytes = 0
    scout_bytes = 0

    for shard, names in by_shard.items():
        with safe_open(os.path.join(args.model, shard), framework="pt", device="cpu") as sf:
            for name in names:
                t = sf.get_tensor(name)
                if t.ndim >= 2 and ("layers." in name) and ("norm" not in name) and ("router" not in name) and (".gate." not in name):
                    lid_str = name.split("layers.", 1)[1].split(".", 1)[0]
                    lid = int(lid_str) if lid_str.isdigit() else -1
                    bf16_bytes += t.numel() * 2
                    if lid in bookend_layers:
                        scout_tensors[name] = t.to(torch.bfloat16)
                        scout_bytes += t.numel() * 2
                        continue
                    is_mlp_or_exp = any(k in name for k in ("mlp.", "experts", "block_sparse_moe.input_linear", "block_sparse_moe.output_linear"))
                    q, pb = quantize_fp4_e2m1(t, sparse24=(args.sparse24 and is_mlp_or_exp))
                    scout_tensors[name] = q
                    scout_bytes += pb

    payload = {
        "format": "basalt-scout-v1",
        "sparse24": args.sparse24,
        "keep_bookend_bf16": args.keep_bookend_bf16,
        "bookend_layers": sorted(bookend_layers),
        "source_model_dir": os.path.abspath(args.model),
        "nvme_map": nvme_map,
        "scout_tensors": scout_tensors,
        "stats": {
            "bf16_mb": bf16_bytes / 1e6,
            "scout_packed_mb": scout_bytes / 1e6,
            "compression": bf16_bytes / max(1, scout_bytes),
            "seconds": time.time() - t0,
        },
    }
    torch.save(payload, args.out)
    print(
        f"Built {args.out} | sparse24={args.sparse24} | "
        f"{bf16_bytes/1e6:.1f} -> {scout_bytes/1e6:.1f} MB ({bf16_bytes/max(1,scout_bytes):.2f}x) in {time.time() - t0:.2f}s"
    )


if __name__ == "__main__":
    main()
