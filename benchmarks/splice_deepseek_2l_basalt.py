"""Splice MXFP4 bookend expert layers from a donor DeepSeek-V4.1 .basalt pack into a base UD-IQ1_M .basalt pack.

Uses basalt-latest/tools/model_file.py directly so headers, 2 MiB section alignment, and SHA-256 digests are
100% byte-compatible with basalt.exe.

Supports experts.layout v5, v7, and v8 (mixed uniform and per-expert layers).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

BASALT_TOOLS = Path(r"E:\Projects\InferenceWork\basalt-latest\tools")
if str(BASALT_TOOLS) not in sys.path:
    sys.path.insert(0, str(BASALT_TOOLS))

from model_file import ModelFile, ModelWriter, COPY_CHUNK  # noqa: E402


@dataclass
class LayerSpec:
    layer: int
    gu_type: int
    d_type: int
    offset: int
    blob_bytes: int
    up_type: int | None = None
    per_expert: list[tuple[int, int, int, int, int]] = field(default_factory=list)  # (e, gu, d, up, blob_bytes)

    def total_bytes(self, n_expert: int) -> int:
        if self.per_expert:
            return sum(x[4] for x in self.per_expert)
        return self.blob_bytes * n_expert


def parse_experts_layout(text: str, n_expert: int) -> tuple[int, dict[int, LayerSpec]]:
    version = 5
    layers: dict[int, LayerSpec] = {}
    elines: list[tuple[int, int, int, int, int, int]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("# experts v"):
            try:
                version = int(line.split("v", 1)[1].split(":", 1)[0].strip())
            except ValueError:
                pass
            continue
        if line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "e":
            # e layer expert gu d up blob_bytes
            _, l, e, gu, d, up, by = parts[:7]
            elines.append((int(l), int(e), int(gu), int(d), int(up), int(by)))
        else:
            l = int(parts[0])
            gu = int(parts[1])
            d = int(parts[2])
            off = int(parts[3])
            by = int(parts[4])
            up = int(parts[5]) if len(parts) >= 6 else None
            layers[l] = LayerSpec(l, gu, d, off, by, up)
    for l, e, gu, d, up, by in elines:
        layers[l].per_expert.append((e, gu, d, up, by))
    for spec in layers.values():
        if spec.per_expert:
            spec.per_expert.sort(key=lambda x: x[0])
            assert len(spec.per_expert) == n_expert, f"layer {spec.layer}: expected {n_expert} experts, got {len(spec.per_expert)}"
    return version, layers


def format_experts_layout(version: int, ordered_layers: list[LayerSpec], n_expert: int, total_bytes: int) -> bytes:
    has_per_expert = any(spec.per_expert for spec in ordered_layers)
    out_ver = max(version, 8 if has_per_expert else (7 if any(s.up_type is not None for s in ordered_layers) else 5))
    lines: list[str] = []
    if out_ver >= 8:
        lines.append(f"# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert {n_expert}, total {total_bytes})")
    elif out_ver == 7:
        lines.append(f"# experts v7: layer gu_type d_type offset blob_bytes up_type (n_expert {n_expert}, total {total_bytes})")
    else:
        lines.append(f"# experts v5: layer gu_type d_type offset blob_bytes (n_expert {n_expert}, total {total_bytes})")
    for spec in ordered_layers:
        if out_ver >= 7:
            up = spec.up_type if spec.up_type is not None else spec.gu_type
            lines.append(f"{spec.layer} {spec.gu_type} {spec.d_type} {spec.offset} {spec.blob_bytes} {up}")
        else:
            lines.append(f"{spec.layer} {spec.gu_type} {spec.d_type} {spec.offset} {spec.blob_bytes}")
        if out_ver >= 8 and spec.per_expert:
            for e, gu, d, up, by in spec.per_expert:
                lines.append(f"e {spec.layer} {e} {gu} {d} {up} {by}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def inspect_pack(path: str) -> None:
    mf = ModelFile(path)
    meta = json.loads(mf.read("meta").decode("utf-8"))
    geo = meta.get("geometry", {})
    n_layers = int(geo.get("block_count", 0))
    n_expert = int(geo.get("expert_count", 0))
    print(f"=== {path} ===")
    print(f"  arch={meta.get('arch')}  layers={n_layers}  n_expert={n_expert}  sections={len(mf.names())}")
    for name in mf.names():
        f_path, off, sz = mf.at(name)
        print(f"  section {name:<32s} {sz/1e9:8.3f} GB  ({os.path.basename(f_path)} @ {off})")
    if "experts.layout" in mf.sections:
        ver, layers = parse_experts_layout(mf.read("experts.layout").decode("utf-8"), n_expert)
        print(f"  experts.layout v{ver}: {len(layers)} layers")
        for l in sorted(layers):
            s = layers[l]
            pe = f" [per-expert:{len(s.per_expert)}]" if s.per_expert else ""
            if l in (0, 1, 2, n_layers // 2, n_layers - 3, n_layers - 2, n_layers - 1):
                print(f"    blk.{l:2d}: gu={s.gu_type:2d} d={s.d_type:2d} blob={s.blob_bytes:>10d} total={s.total_bytes(n_expert)/1e9:6.3f} GB{pe}")


def stream_layer_chunks(plan: list[tuple[int, str, int, int, str]]) -> bytes:
    total = sum(sz for _, _, _, sz, _ in plan)
    done = 0
    t0 = time.time()
    for layer, src_path, abs_off, sz, tag in plan:
        with open(src_path, "rb") as f:
            f.seek(abs_off)
            left = sz
            while left > 0:
                buf = f.read(min(COPY_CHUNK, left))
                if not buf:
                    raise IOError(f"short read on {src_path} at layer {layer}")
                left -= len(buf)
                done += len(buf)
                yield buf
        dt = max(time.time() - t0, 1e-6)
        print(
            f"  [experts] blk.{layer:2d} ({tag:<5s}) {sz/1e9:5.2f} GB  |  "
            f"{done/1e9:6.2f}/{total/1e9:6.2f} GB ({done/total*100:5.1f}%)  @ {done/1e6/dt:6.1f} MB/s",
            flush=True,
        )


def splice(base_path: str, donor_path: str, out_path: str, donor_layers: set[int], force: bool) -> None:
    out = Path(out_path)
    if out.exists() and not force:
        raise SystemExit(f"Output already exists: {out} (pass --force to overwrite)")
    out.parent.mkdir(parents=True, exist_ok=True)

    base = ModelFile(base_path)
    donor = ModelFile(donor_path)
    base_meta = json.loads(base.read("meta").decode("utf-8"))
    donor_meta = json.loads(donor.read("meta").decode("utf-8"))

    b_geo = base_meta["geometry"]
    d_geo = donor_meta["geometry"]
    n_layers = int(b_geo["block_count"])
    n_expert = int(b_geo["expert_count"])
    assert int(d_geo["block_count"]) == n_layers and int(d_geo["expert_count"]) == n_expert, "Geometry mismatch!"

    b_ver, b_layers = parse_experts_layout(base.read("experts.layout").decode("utf-8"), n_expert)
    d_ver, d_layers = parse_experts_layout(donor.read("experts.layout").decode("utf-8"), n_expert)

    b_exp_file, b_exp_off, _ = base.at("experts")
    d_exp_file, d_exp_off, _ = donor.at("experts")

    new_specs: list[LayerSpec] = []
    copy_plan: list[tuple[int, str, int, int, str]] = []
    cursor = 0
    for l in range(n_layers):
        if l in donor_layers:
            src_spec = d_layers[l]
            src_file, sec_off, tag = d_exp_file, d_exp_off, "DONOR"
        else:
            src_spec = b_layers[l]
            src_file, sec_off, tag = b_exp_file, b_exp_off, "BASE"
        sz = src_spec.total_bytes(n_expert)
        new_specs.append(
            LayerSpec(
                layer=l,
                gu_type=src_spec.gu_type,
                d_type=src_spec.d_type,
                offset=cursor,
                blob_bytes=src_spec.blob_bytes,
                up_type=src_spec.up_type,
                per_expert=list(src_spec.per_expert),
            )
        )
        copy_plan.append((l, src_file, sec_off + src_spec.offset, sz, tag))
        cursor += sz

    new_layout_bytes = format_experts_layout(max(b_ver, d_ver), new_specs, n_expert, cursor)
    print(f"Planned experts section: {cursor/1e9:.2f} GB ({len(donor_layers)} donor layers: {sorted(donor_layers)})")

    base_meta["name"] = f"{base_meta.get('name', 'DeepSeek-V4.1-Flash')}-2L-MXFP4-MMAScout"
    base_meta["mmascout_bookend"] = {
        "base": os.path.basename(base_path),
        "donor": os.path.basename(donor_path),
        "donor_layers": sorted(donor_layers),
    }
    new_meta_bytes = json.dumps(base_meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    tmp_out = str(out) + ".part"
    t0 = time.time()
    w = ModelWriter(tmp_out)
    try:
        for name in base.names():
            if name == "experts":
                print(f"[write] experts ({cursor/1e9:.2f} GB)...", flush=True)
                written = w.add_chunks("experts", stream_layer_chunks(copy_plan))
                assert written == cursor, f"experts wrote {written} != {cursor}"
            elif name == "experts.layout":
                print(f"[write] experts.layout ({len(new_layout_bytes)} B)...", flush=True)
                w.add_bytes("experts.layout", new_layout_bytes)
            elif name == "meta":
                print(f"[write] meta ({len(new_meta_bytes)} B)...", flush=True)
                w.add_bytes("meta", new_meta_bytes)
            else:
                sec_file, sec_off, sec_sz = base.at(name)
                ts = time.time()
                print(f"[copy ] {name:<32s} ({sec_sz/1e9:6.2f} GB)...", end="", flush=True)
                w.add_file(name, sec_file, sec_off, sec_sz)
                dt = max(time.time() - ts, 1e-6)
                print(f" done in {dt:.1f}s ({sec_sz/1e6/dt:.0f} MB/s)", flush=True)
        w.close()
    except BaseException:
        try:
            w.f.close()
        except Exception:
            pass
        if os.path.exists(tmp_out):
            os.remove(tmp_out)
        raise

    if out.exists():
        out.unlink()
    os.replace(tmp_out, str(out))
    total_dt = time.time() - t0
    print(f"DONE: {out} ({out.stat().st_size/1e9:.2f} GB) in {total_dt/60:.1f} min", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", help="Inspect a .basalt pack and exit")
    ap.add_argument("--base", help="Base .basalt pack (e.g. UD-IQ1_M)")
    ap.add_argument("--donor", help="Donor .basalt pack (e.g. MXFP4 -01.basalt)")
    ap.add_argument("--out", help="Output spliced .basalt path")
    ap.add_argument("--layers", default="0,1,38,39", help="Comma-separated donor layer indices")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.inspect:
        inspect_pack(args.inspect)
        return
    if not (args.base and args.donor and args.out):
        ap.error("--base, --donor, and --out are required unless --inspect is given")
    donor_layers = {int(x.strip()) for x in args.layers.split(",") if x.strip()}
    splice(args.base, args.donor, args.out, donor_layers, args.force)


if __name__ == "__main__":
    main()
