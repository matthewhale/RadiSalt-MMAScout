"""Keep the first diagram layouts. Recolor added work and remove first-person labels."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SRC = Path(r"C:\Users\mhale\.grok\agent-host-daemon\projects\C-Projects-LocalLLM\assets")
OUT = Path(r"C:\Projects\MMAScout-Strix-Halo\docs")
FONT = r"C:\Windows\Fonts\arialbd.ttf"
FONT_REG = r"C:\Windows\Fonts\arial.ttf"

EMERALD = np.array([62, 176, 132], dtype=np.uint8)
SLATE = np.array([156, 164, 176], dtype=np.uint8)
CYAN = np.array([92, 176, 204], dtype=np.uint8)
BLUE = np.array([92, 156, 206], dtype=np.uint8)


def dilate(mask: np.ndarray) -> np.ndarray:
    img = Image.fromarray((mask.astype(np.uint8) * 255))
    return np.array(img.filter(ImageFilter.MaxFilter(3))) > 0


def long_strokes(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    keep = np.zeros_like(mask, dtype=bool)
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if seen[y0, x0]:
            continue
        stack = [(y0, x0)]
        seen[y0, x0] = True
        pts = []
        minx = maxx = x0
        miny = maxy = y0
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            minx, maxx = min(minx, x), max(maxx, x)
            miny, maxy = min(miny, y), max(maxy, y)
            for ny in range(y - 1, y + 2):
                for nx in range(x - 1, x + 2):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
        bw, bh = maxx - minx + 1, maxy - miny + 1
        if len(pts) >= 60 and (bw >= 70 or bh >= 40) and len(pts) < 0.6 * bw * bh:
            for y, x in pts:
                keep[y, x] = True
    return keep


def recolor(arr: np.ndarray, generation: bool) -> np.ndarray:
    r = arr[:, :, 0].astype(np.int16)
    g = arr[:, :, 1].astype(np.int16)
    b = arr[:, :, 2].astype(np.int16)
    green = (g > r + 8) & (g > b + 2) & (g > 48)
    gold = (r > 100) & (g > 70) & (b < 130) & (r > b + 18)
    cyan = (b > r + 12) & (g > 60) & (b > 90) & ~green
    purple = (b > 80) & (r > 50) & (b > g + 4) & (r + 8 > g) & ~cyan
    blue = (b > r + 16) & (b > g + 6) & (b > 85) & ~cyan
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    gray = (mx - mn < 28) & (mx > 64) & (mx < 190)
    dark = (mx < 70)

    out = arr.copy()
    # Added work uses one emerald. Stock stays slate. Planned stays cyan.
    added = green | gold | purple
    out[added] = EMERALD
    out[gray] = SLATE
    out[cyan] = CYAN
    if generation:
        h, w = r.shape
        xs = np.arange(w)[None, :]
        second = (xs > int(w * 0.23)) & (xs < int(w * 0.50))
        out[blue & second] = BLUE
        strokes = long_strokes(blue & second)
        out[strokes] = BLUE
        out[dilate(strokes) & dark] = BLUE

    strokes = long_strokes(added)
    out[strokes] = EMERALD
    out[dilate(strokes) & dark] = EMERALD

    text = (r > 165) & (g > 165) & (b > 165)
    lifted = np.clip(out.astype(np.int16) + 12, 0, 255).astype(np.uint8)
    out[text] = lifted[text]
    return out


def replace(img: Image.Image, box, text, size, bold=True, color=(236, 242, 246)):
    x0, y0, x1, y1 = box
    sample = img.getpixel((max(0, x0 - 4), min(img.height - 1, (y0 + y1) // 2)))
    draw = ImageDraw.Draw(img)
    draw.rectangle(box, fill=sample)
    font = ImageFont.truetype(FONT if bold else FONT_REG, size)
    draw.text((x0 + 1, y0), text, font=font, fill=color)


def architecture() -> Image.Image:
    src = np.array(Image.open(SRC / "mmascout-strix-halo-v0.7.0-architecture.jpg").convert("RGB"))
    img = Image.fromarray(recolor(src, False))
    replace(img, (392, 14, 920, 38), "What Was Added vs. Stock Radiance 2.10.1", 18, True, (62, 176, 132))
    replace(
        img,
        (384, 124, 748, 144),
        "(Unified LPDDR5X + Win32 DirectIO)   (+ ADDED)",
        12,
        False,
        (220, 226, 232),
    )
    replace(
        img,
        (300, 346, 828, 366),
        "3. STRIX HALO RDNA 3.5 EXECUTION ENGINE (gfx1151 WMMA)   (+ ADDED)",
        13,
        True,
        (236, 242, 246),
    )
    return img


def generations() -> Image.Image:
    src = np.array(Image.open(SRC / "mmascout-strix-halo-v0.7.0-generation-changes.jpg").convert("RGB"))
    img = Image.fromarray(recolor(src, True))
    replace(img, (746, 147, 828, 166), "(Current)", 12, False, (210, 230, 220))
    return img


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for stem, img in (
        ("mmascout-strix-halo-v0.7.0-architecture", architecture()),
        ("mmascout-strix-halo-v0.7.0-generation-changes", generations()),
    ):
        img.save(OUT / f"{stem}.png")
        img.convert("RGB").save(OUT / f"{stem}.jpg", quality=95)
        print(OUT / f"{stem}.png")


if __name__ == "__main__":
    main()
