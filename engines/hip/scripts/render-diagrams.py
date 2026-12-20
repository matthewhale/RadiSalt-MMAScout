"""Redraw the first-generation diagram layouts with stronger stock/added borders."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(r"C:\Projects\MMAScout-Strix-Halo\docs")
REG = r"C:\Windows\Fonts\arial.ttf"
BOLD = r"C:\Windows\Fonts\arialbd.ttf"

BG = (8, 12, 22)
WHITE = (244, 247, 252)
MUTED = (176, 186, 200)
LIME = (57, 255, 20)
GOLD = (255, 196, 0)
CYAN = (0, 212, 255)
GRAY = (150, 160, 174)

STOCK_FILL = (24, 30, 42)
ADDED_FILL = (12, 38, 26)
CHANGED_FILL = (42, 30, 12)
PLAN_FILL = (12, 28, 46)


def F(size: int, bold: bool = False):
    return ImageFont.truetype(BOLD if bold else REG, size)


def wrap(draw, text, font, width):
    lines = []
    for raw in text.split("\n"):
        words = raw.split()
        if not words:
            lines.append("")
            continue
        cur = words[0]
        for w in words[1:]:
            trial = cur + " " + w
            if draw.textlength(trial, font=font) <= width:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def dashed_rect(draw, box, color, width, radius=14):
    x0, y0, x1, y1 = box
    dash, gap = 18, 10
    def spans(a, b):
        p = a
        while p < b:
            yield p, min(b, p + dash)
            p += dash + gap
    for a, b in spans(x0 + radius, x1 - radius):
        draw.line([(a, y0), (b, y0)], fill=color, width=width)
        draw.line([(a, y1), (b, y1)], fill=color, width=width)
    for a, b in spans(y0 + radius, y1 - radius):
        draw.line([(x0, a), (x0, b)], fill=color, width=width)
        draw.line([(x1, a), (x1, b)], fill=color, width=width)


def panel(draw, box, kind, radius=14):
    fill = {"stock": STOCK_FILL, "added": ADDED_FILL, "changed": CHANGED_FILL, "planned": PLAN_FILL}[kind]
    edge = {"stock": GRAY, "added": LIME, "changed": GOLD, "planned": CYAN}[kind]
    width = {"stock": 2, "added": 8, "changed": 8, "planned": 6}[kind]
    draw.rounded_rectangle(box, radius=radius, fill=fill)
    if kind == "planned":
        dashed_rect(draw, box, edge, width, radius)
    else:
        draw.rounded_rectangle(box, radius=radius, outline=edge, width=width)
    return edge


def text_block(draw, xy, text, font, fill, width, leading):
    x, y = xy
    for line in wrap(draw, text, font, width):
        draw.text((x, y), line, font=font, fill=fill)
        y += leading
    return y


def arrow(draw, x0, y, x1, color=LIME):
    draw.line([(x0, y), (x1 - 10, y)], fill=color, width=4)
    draw.polygon([(x1, y), (x1 - 14, y - 7), (x1 - 14, y + 7)], fill=color)


def save(img, stem):
    png = OUT / f"{stem}.png"
    jpg = OUT / f"{stem}.jpg"
    img.save(png)
    img.convert("RGB").save(jpg, quality=95)
    print(png)


def architecture():
    W, H = 2560, 1440
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    d.text((36, 18), "MMAScout-Strix-Halo v0.7.0", font=F(40, True), fill=WHITE)
    d.text((620, 26), "What Was Added vs. Stock Radiance 2.10.1", font=F(30, True), fill=LIME)
    d.text(
        (36, 72),
        "Full Windows 11 Inference Data-Flow & 3-Tier Unified-Memory Engine  |  AMD Strix Halo gfx1151 (Radeon 8060S, 128-512 GB LPDDR5X)",
        font=F(18),
        fill=MUTED,
    )

    legend = [
        ("stock", "STOCK  Radiance 2.10.1"),
        ("added", "ADDED  v0.7.0"),
        ("changed", "CHANGED"),
        ("planned", "PLANNED  192-512 GB"),
    ]
    lx = 1480
    for kind, label in legend:
        panel(d, (lx, 108, lx + 34, 136), kind, radius=6)
        d.text((lx + 44, 110), label, font=F(16, True), fill=WHITE)
        lx += 260

    # Section 1
    d.text((36, 156), "1. FRONTEND & ROUTING", font=F(22, True), fill=WHITE)
    panel(d, (36, 192, 700, 340), "stock")
    d.text((56, 206), "Prompt & API   STOCK 2.10.1", font=F(20, True), fill=WHITE)
    text_block(d, (56, 240), "OpenAI / Anthropic / vLLM API\nRequest protocol unchanged from stock Radiance.", F(18), (220, 226, 234), 620, 26)

    panel(d, (36, 356, 700, 500), "added")
    d.text((56, 370), "Visible Window Launcher + File Log   ADDED", font=F(20, True), fill=LIME)
    text_block(d, (56, 404), "Own window, stays open on exit.\nLive output teed to a log file.", F(18), WHITE, 620, 26)

    panel(d, (36, 516, 700, 760), "added")
    d.text((56, 530), "Dense Attn Guardrail   ADDED", font=F(20, True), fill=LIME)
    text_block(
        d,
        (56, 566),
        "Strictly dense INT8/BF16 attention\n(Q/K/V/O + GDN/SSM + Router).\n4-bit W4NL-64 FWHT128 routed experts.\n3.57x smaller weights (18.65 GiB).",
        F(18),
        WHITE,
        620,
        28,
    )

    panel(d, (36, 776, 700, 1048), "added")
    d.text((56, 790), "MoE Router + Scout Tracker   ADDED", font=F(20, True), fill=LIME)
    text_block(
        d,
        (56, 826),
        "Top-K expert gate.\nScout frequency and unique-expert ratio.\nTelemetry |U_L| / (M * top_k).\n--scout-k 7 CLI.",
        F(18),
        WHITE,
        620,
        28,
    )

    # Section 2
    d.text((740, 156), "2. UNIFIED 3-TIER MEMORY HIERARCHY", font=F(22, True), fill=WHITE)
    d.text((740, 186), "Unified LPDDR5X + Win32 DirectIO    ADDED", font=F(16, True), fill=LIME)
    panel(d, (740, 214, 1860, 500), "added", radius=16)
    tiers = [
        (760, "TIER 1", "Unified VRAM Hot", "Radeon 8060S\n128 GB unified\nLPDDR5X, 256 GB/s\n--vram-cap per node"),
        (1120, "TIER 2", "Zero-Copy Pinned", "Shared LPDDR5X\n970 MiB embed\nNo PCIe copy\noverhead"),
        (1480, "TIER 3", "Win32 DirectFile", "NO_BUFFERING\nOVERLAPPED 4096B\n64-wide read_batch\nZero OS page-cache"),
    ]
    for x, tag, title, body in tiers:
        panel(d, (x, 236, x + 340, 478), "added", radius=12)
        d.text((x + 16, 250), tag, font=F(14, True), fill=LIME)
        d.text((x + 16, 274), title, font=F(18, True), fill=WHITE)
        text_block(d, (x + 16, 310), body, F(16), (230, 255, 236), 300, 24)

    # Section 3
    d.text((740, 524), "3. STRIX HALO RDNA 3.5 EXECUTION ENGINE (gfx1151 WMMA)    ADDED", font=F(20, True), fill=WHITE)
    panel(d, (740, 560, 1860, 1048), "added", radius=16)
    panel(d, (764, 588, 1288, 1020), "added", radius=12)
    d.text((784, 606), "libhalo WMMA + DFlash2 M=8", font=F(20, True), fill=LIME)
    text_block(
        d,
        (784, 650),
        "853-node Win32 hipGraph tape.\nDFlash2 K=7 block verify.\n4.27 tok/step, 46.8% accept.\n3,301 tok/s prefill.",
        F(18),
        WHITE,
        470,
        32,
    )
    panel(d, (1312, 588, 1836, 1020), "added", radius=12)
    d.text((1332, 606), "Unified-Bus Guard", font=F(20, True), fill=LIME)
    text_block(
        d,
        (1332, 650),
        "Disables CPU-Tail co-exec on\nunified APUs.\nPrevents LPDDR5X bus steal.\nAmortizes weights across the\nM=8 verify batch.",
        F(18),
        WHITE,
        470,
        32,
    )

    # Section 4
    d.text((1900, 156), "4. HYBRID KV ENGINE & CLUSTER", font=F(22, True), fill=WHITE)
    panel(d, (1900, 192, 2524, 500), "added")
    d.text((1920, 208), "Hybrid k8v4 + SWA KV   ADDED", font=F(18, True), fill=LIME)
    text_block(
        d,
        (1920, 246),
        "Local SWA-2048 drafter: BF16\n(30 MiB fixed).\nGlobal layers: custom RAD_K8V4.\nINT8 K + group-32 INT4 V = 404 B/tok/head.\n8.52 KiB/tok, 701 MiB for 65k ctx.",
        F(17),
        WHITE,
        570,
        28,
    )

    panel(d, (1900, 520, 2524, 760), "changed")
    d.text((1920, 536), "LM Head & Metrics   CHANGED", font=F(18, True), fill=GOLD)
    text_block(
        d,
        (1920, 574),
        "Prometheus DirectIO MB/s and\nScout Ratio gauges.\nSSE streaming kept from stock.\nUnique-expert ratio added.",
        F(17),
        WHITE,
        570,
        28,
    )

    panel(d, (1900, 780, 2524, 1048), "planned")
    d.text((1920, 796), "Heterogeneous Cluster   PLANNED", font=F(18, True), fill=CYAN)
    text_block(
        d,
        (1920, 834),
        "192 / 256 / 512 GB nodes.\n128+64, 2x128, 4x128.\nProportional --vram-cap.\n5528 MoE + 1M context.\nDesigned, not built.",
        F(17),
        WHITE,
        570,
        28,
    )

    arrow(d, 700, 430, 740)
    arrow(d, 1860, 760, 1900)

    # Bottom telemetry, same strip layout as the first diagram
    panel(d, (36, 1072, 2524, 1404), "stock", radius=16)
    d.rounded_rectangle((36, 1072, 2524, 1404), radius=16, outline=GRAY, width=2)
    d.text((56, 1088), "MEASURED TELEMETRY    AMD Strix Halo gfx1151, Radeon 8060S, Windows 11    Dec 19 2026", font=F(20, True), fill=WHITE)

    tiles = [
        ("stock", "Stock BF16 Baseline", "17.4 tok/s decode\n65.7 GiB VRAM\n1,382 MiB 64k KV"),
        ("added", "Hybrid + k8v4  K=1", "18.6 GiB VRAM\n607 MiB 64k KV\n3/3 8k Passkey"),
        ("added", "Hybrid + k8v4 + DFlash2 K=7", "116.8 tok/s peak (6.7x)\n85.3 tok/s @ 32k\n3,301 tok/s prefill\n3/3 32k Passkey"),
        ("planned", "Cluster Scale Target", "192 / 256 / 512 GB unified\n5528 MoE + Win32 DirectIO\n1M k8v4 KV"),
    ]
    x = 56
    for kind, title, body in tiles:
        panel(d, (x, 1132, x + 590, 1376), kind, radius=12)
        d.text((x + 18, 1148), title, font=F(18, True), fill=WHITE)
        text_block(d, (x + 18, 1186), body, F(18), (235, 240, 246), 550, 28)
        x += 612

    save(img, "mmascout-strix-halo-v0.7.0-architecture")


def icon(draw, kind, x, y, color):
    draw.rounded_rectangle((x, y, x + 36, y + 36), radius=6, outline=color, width=2)
    if kind == "w":
        draw.rectangle((x + 10, y + 10, x + 26, y + 26), outline=color, width=2)
    elif kind == "kv":
        draw.ellipse((x + 8, y + 8, x + 28, y + 28), outline=color, width=2)
    elif kind == "io":
        draw.polygon([(x + 18, y + 8), (x + 28, y + 26), (x + 8, y + 26)], outline=color)
    elif kind == "exe":
        draw.line([(x + 10, y + 26), (x + 18, y + 10), (x + 26, y + 26)], fill=color, width=2)
    else:
        draw.ellipse((x + 10, y + 10, x + 26, y + 26), outline=color, width=2)


def generations():
    W, H = 2560, 1440
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    d.text((36, 18), "MMAScout-Strix-Halo v0.7.0", font=F(38, True), fill=WHITE)
    d.text((560, 26), "Generation Changes: Stock Radiance 2.10.1  ->  MMAScout Engine Evolution", font=F(26, True), fill=LIME)
    d.text(
        (36, 72),
        "Subsystem-by-subsystem breakdown of what was inherited from base Radiance vs. built for AMD Strix Halo (gfx1151) and 128-512 GB unified memory",
        font=F(18),
        fill=MUTED,
    )

    cols = [
        ("stock", "GEN 0: BASE RADIANCE 2.10.1", "Linux upstream", [
            ("w", "Weights: Uniform BF16 / FP8 / IQR (.rad container)"),
            ("kv", "KV Cache: BF16 or uniform INT8 (1,382 MiB @ 64k BF16)"),
            ("io", "Disk I/O: Linux O_DIRECT POSIX pread"),
            ("exe", "Execution: Linux ROCm HIP, no Windows native support"),
            ("spd", "Baseline Speed: 17.4 tok/s (BF16, 65.7 GiB VRAM)"),
        ]),
        ("changed", "GEN 1: RADIANCE 2.10.1-WIN", "Strix Halo port", [
            ("exe", "Native Win11 + TheRock ROCm 10.1 + libhalo RDNA 3.5 WMMA"),
            ("w", "Win32 hipGraph tape capture (838-853 GPU nodes)"),
            ("io", "Bug Found: win32_compat unistd.h defined O_DIRECT = 0"),
            ("kv", "KV: BF16 / I8 only, no asymmetric k8v4 kernels"),
            ("spd", "Unified Memory: CPU-tail co-exec could contend on LPDDR5X bus"),
        ]),
        ("added", "GEN 2: MMASCOUT-STRIX-HALO v0.7.0", "Current", [
            ("w", "Pillar 1: Hybrid Recipe. Dense INT8/BF16 Attn/GDN/Router + 4-bit W4NL-64 FWHT128 Experts, 3.57x smaller"),
            ("exe", "Pillar 2: --scout-k 7 DFlash2 M=8 Verify (4.27 tok/step, 46.8% accept) + Unique-Expert Ratio"),
            ("io", "Pillar 3: Native Win32 4096B DirectFile + 64-wide read_batch + Unified-bus CPU-Tail Guard + --vram-cap"),
            ("kv", "Pillar 4: Custom libhalo RAD_K8V4 (INT8 K + group-32 INT4 V = 404 B/tok/head, 8.52 KiB/tok) + BF16 SWA-2048 drafter"),
            ("spd", "UX: Standalone Visible-Window Launcher (-NoExit + live file log)"),
        ]),
        ("planned", "GEN 3: HETEROGENEOUS HALO CLUSTER", "192 / 256 / 512 GB", [
            ("w", "Mixed-Size Node Splitting: 128+64 GB (192 GB), 2x128 (256 GB), 4x128 (512 GB)"),
            ("exe", "Proportional per-node --vram-cap + core/fleet EP/TP routing"),
            ("kv", "Aggregate 512 GB/s to 1 TB/s LPDDR5X bandwidth"),
            ("io", "5528 MoE (DeepSeek-V4.1-Flash) + 1M context via k8v4 + Win32 DirectIO cold tier"),
            ("spd", "Status: designed, not running yet"),
        ]),
    ]

    x = 28
    col_w = 600
    for kind, title, sub, rows in cols:
        edge = panel(d, (x, 116, x + col_w, 1048), kind, radius=16)
        d.text((x + 18, 132), title, font=F(18, True), fill=WHITE)
        d.text((x + 18, 160), sub, font=F(16, True), fill=edge)
        y = 206
        for ik, line in rows:
            icon(d, ik, x + 18, y, edge)
            text_block(d, (x + 66, y - 2), line, F(16), WHITE, col_w - 92, 22)
            y += 156
        if x + col_w < 2400:
            arrow(d, x + col_w + 4, 560, x + col_w + 28, edge)
        x += 632

    # Badge on current column
    d.rounded_rectangle((1368, 100, 1688, 128), radius=8, fill=LIME)
    d.text((1384, 104), "CURRENT  v0.7.0 MEASURED", font=F(14, True), fill=(8, 16, 10))

    panel(d, (28, 1072, 2532, 1408), "added", radius=16)
    d.text((48, 1088), "MEASURED GENERATION JUMP ON STRIX HALO    Qwen4-35B-A3B, gfx1151, Dec 19 2026", font=F(20, True), fill=LIME)
    jumps = [
        ("stock", "Decode Speed", "17.4 -> 36.9 tok/s (K=1)\n-> 116.8 tok/s (K=7, 6.7x)"),
        ("added", "32k Context Decode", "16.2 -> 85.3 tok/s (5.3x)"),
        ("added", "Prompt Prefill", "1,420 -> 3,301 tok/s (2.3x)"),
        ("changed", "Total VRAM", "65.7 GiB -> 19.3 GiB\n(3.4x smaller) | 64k KV\n1,382 -> 701 MiB"),
        ("changed", "Canary checks", "GSM8K-8 8/8\nHumanEval-8 8/8\n32k Passkey 3/3"),
    ]
    x = 48
    for kind, title, body in jumps:
        panel(d, (x, 1132, x + 476, 1380), kind, radius=12)
        d.text((x + 16, 1148), title, font=F(18, True), fill=WHITE)
        text_block(d, (x + 16, 1186), body, F(17), (235, 240, 246), 440, 26)
        x += 492

    save(img, "mmascout-strix-halo-v0.7.0-generation-changes")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    architecture()
    generations()
