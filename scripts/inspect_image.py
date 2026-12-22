"""Textual image inspector: ASCII luminance map, colour names per region, statistics."""

from __future__ import annotations

import sys
import numpy as np
from PIL import Image
import cv2

RAMP = " .:-=+*#%@"

COLOR_NAMES = {
    "black": (0, 0, 0), "white": (255, 255, 255), "gray": (128, 128, 128), "red": (220, 30, 30),
    "orange": (245, 130, 32), "yellow": (250, 215, 50), "green": (40, 160, 70), "lime": (150, 230, 60),
    "teal": (30, 140, 140), "cyan": (60, 200, 230), "blue": (40, 90, 220), "navy": (20, 35, 90),
    "purple": (120, 50, 180), "magenta": (220, 40, 180), "pink": (245, 150, 185), "brown": (130, 80, 45),
    "tan": (210, 175, 130), "beige": (230, 215, 185), "olive": (128, 128, 40), "darkgreen": (20, 70, 35),
    "skyblue": (120, 180, 240), "darkblue": (15, 35, 110), "gold": (255, 200, 60), "maroon": (110, 25, 40),
}


def color_name(rgb: np.ndarray) -> str:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    best = np.full(r.shape, "gray", dtype=object)
    bestd = np.full(r.shape, 1e9, dtype=np.float32)
    for name, (cr, cg, cb) in COLOR_NAMES.items():
        d = (r - cr) ** 2 + (g - cg) ** 2 + (b - cb) ** 2
        m = d < bestd
        best[m] = name
        bestd[m] = d[m]
    return best


def inspect(path: str, cols: int = 72, rows: int = 36) -> None:
    img = Image.open(path).convert("RGB")
    a = np.asarray(img, dtype=np.float32)
    h, w = a.shape[:2]
    small = cv2.resize(a, (cols, rows), interpolation=cv2.INTER_AREA)
    lum = (0.2126 * small[..., 0] + 0.7152 * small[..., 1] + 0.0722 * small[..., 2]) / 255.0
    print(f"=== {path} ({w}x{h}) mean={a.mean():.1f} std={a.std():.1f} ===")
    print("luminance map (dark→bright):")
    for r in range(rows):
        print("".join(RAMP[min(9, int(lum[r, c] * 10))] for c in range(cols)))
    # colour grid (every 2 cells → 36x18)
    csmall = cv2.resize(a, (36, 18), interpolation=cv2.INTER_AREA)
    names = color_name(csmall)
    print("colour map:")
    for r in range(18):
        print(" ".join(f"{names[r, c][:5]:>5}" for c in range(36)))
    # region means
    print("region mean RGB / dominant colour:")
    for name, (y0, y1, x0, x1) in {
        "top-left": (0, h // 3, 0, w // 3), "top-center": (0, h // 3, w // 3, 2 * w // 3), "top-right": (0, h // 3, 2 * w // 3, w),
        "mid-left": (h // 3, 2 * h // 3, 0, w // 3), "center": (h // 3, 2 * h // 3, w // 3, 2 * w // 3), "mid-right": (h // 3, 2 * h // 3, 2 * w // 3, w),
        "bot-left": (2 * h // 3, h, 0, w // 3), "bot-center": (2 * h // 3, h, w // 3, 2 * w // 3), "bot-right": (2 * h // 3, h, 2 * w // 3, w),
    }.items():
        reg = a[y0:y1, x0:x1]
        m = reg.reshape(-1, 3).mean(axis=0)
        cn = color_name(np.array([[m]]))[0, 0]
        print(f"  {name:10s} rgb=({m[0]:5.0f},{m[1]:5.0f},{m[2]:5.0f}) {cn}")
    gray = cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 60, 140).mean() / 255.0
    print(f"edge density={edges:.3f}  unique colours≈{len(np.unique((a // 8).astype(int).reshape(-1, 3), axis=0))}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        inspect(p)
