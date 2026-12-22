"""Colour utilities: named colours, conversions, gradients, adjustments."""

from __future__ import annotations

import colorsys
import numpy as np

RGB = tuple[float, float, float]

# CSS-style named colours (sRGB 0-255).
_NAMED_255: dict[str, tuple[int, int, int]] = {
    "black": (0, 0, 0), "white": (255, 255, 255), "red": (220, 30, 30), "crimson": (200, 20, 50),
    "dark red": (139, 0, 0), "maroon": (128, 0, 0), "orange": (245, 130, 32), "dark orange": (255, 140, 0),
    "amber": (255, 191, 0), "yellow": (250, 215, 50), "gold": (255, 200, 60), "golden": (255, 195, 70),
    "green": (40, 160, 70), "dark green": (20, 90, 40), "light green": (140, 210, 120), "lime": (150, 230, 60),
    "olive": (128, 128, 40), "emerald": (30, 170, 110), "forest green": (34, 110, 60), "mint": (150, 230, 190),
    "teal": (30, 140, 140), "turquoise": (64, 224, 208), "cyan": (40, 200, 230), "aqua": (90, 220, 240),
    "blue": (40, 90, 220), "dark blue": (15, 35, 110), "navy": (15, 30, 80), "sky blue": (110, 180, 240),
    "light blue": (150, 200, 250), "royal blue": (50, 80, 200), "cobalt": (30, 80, 190), "azure": (60, 150, 240),
    "indigo": (70, 50, 170), "purple": (120, 50, 180), "violet": (150, 90, 220), "lavender": (190, 170, 240),
    "magenta": (220, 40, 180), "pink": (245, 150, 185), "hot pink": (255, 80, 160), "rose": (230, 90, 120),
    "brown": (130, 80, 45), "dark brown": (75, 45, 25), "light brown": (180, 130, 80), "tan": (210, 175, 130),
    "beige": (230, 215, 185), "cream": (250, 240, 215), "ivory": (255, 250, 235),
    "grey": (140, 140, 145), "gray": (140, 140, 145), "dark grey": (70, 70, 78), "dark gray": (70, 70, 78),
    "light grey": (200, 200, 205), "light gray": (200, 200, 205), "silver": (195, 200, 210),
    "charcoal": (45, 48, 55), "slate": (90, 105, 125), "steel": (120, 140, 160),
    "skin": (235, 185, 150), "peach": (250, 200, 165), "bronze": (190, 120, 60), "copper": (200, 110, 70),
    "rust": (170, 80, 40), "terracotta": (200, 110, 80), "sand": (225, 205, 160), "khaki": (190, 180, 120),
    "coral": (250, 120, 100), "salmon": (250, 150, 130), "burgundy": (130, 20, 40), "plum": (120, 40, 110),
    "mustard": (215, 170, 40), "olive green": (110, 125, 45), "sage": (150, 175, 140), "moss": (90, 120, 60),
    "wine": (110, 25, 50), "chocolate": (90, 50, 30), "coffee": (95, 65, 45), "sandstone": (215, 185, 140),
    "snow": (245, 248, 255), "ice": (200, 230, 250), "frost": (220, 240, 255), "fire": (255, 120, 30),
    "blood": (150, 10, 15), "neon green": (80, 255, 120), "neon pink": (255, 60, 200), "neon blue": (60, 180, 255),
    "electric blue": (60, 160, 255), "midnight": (10, 15, 40), "midnight blue": (15, 25, 70),
    "sepia": (170, 130, 85), "jet": (20, 20, 24), "pearl": (240, 235, 225), "denim": (60, 90, 150),
    "marble": (235, 235, 240), "granite": (130, 130, 135), "obsidian": (18, 18, 26), "mahogany": (100, 45, 30),
    "oak": (170, 125, 70), "pine": (40, 95, 60), "bark": (95, 70, 50), "leaf": (60, 150, 60),
}

NAMED_COLORS: dict[str, RGB] = {k: (r / 255.0, g / 255.0, b / 255.0) for k, (r, g, b) in _NAMED_255.items()}
# Aliases
NAMED_COLORS["grey"] = NAMED_COLORS["gray"] = (140 / 255.0, 140 / 255.0, 145 / 255.0)


def hex_to_rgb(h: str) -> RGB:
    h = h.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def rgb_to_hex(c: RGB) -> str:
    return "#%02x%02x%02x" % tuple(int(max(0, min(1, v)) * 255 + 0.5) for v in c)


def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def clip_rgb(c: RGB) -> RGB:
    return (clamp01(c[0]), clamp01(c[1]), clamp01(c[2]))


def mix(a: RGB, b: RGB, t: float) -> RGB:
    t = clamp01(t)
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def mix255(a: RGB, b: RGB, t: float) -> tuple[int, int, int]:
    c = mix(a, b, t)
    return tuple(int(clamp01(v) * 255 + 0.5) for v in c)  # type: ignore[return-value]


def shade(c: RGB, factor: float) -> RGB:
    """Multiply luminance (factor < 1 darker, > 1 lighter via screen-ish lift)."""
    if factor <= 1.0:
        return (clamp01(c[0] * factor), clamp01(c[1] * factor), clamp01(c[2] * factor))
    t = min(1.0, factor - 1.0)
    return (clamp01(c[0] + (1 - c[0]) * t), clamp01(c[1] + (1 - c[1]) * t), clamp01(c[2] + (1 - c[2]) * t))


def luminance(c: RGB) -> float:
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def saturate(c: RGB, amount: float) -> RGB:
    """amount 1 = unchanged, 0 = grey, >1 = more saturated."""
    l = luminance(c)
    return clip_rgb((l + (c[0] - l) * amount, l + (c[1] - l) * amount, l + (c[2] - l) * amount))


def adjust_hsv(c: RGB, dh: float = 0.0, ds: float = 0.0, dv: float = 0.0) -> RGB:
    h, s, v = colorsys.rgb_to_hsv(*clip_rgb(c))
    h = (h + dh) % 1.0
    s = clamp01(s * (1 + ds) if ds < 0 else s + (1 - s) * ds)
    v = clamp01(v * (1 + dv) if dv < 0 else v + (1 - v) * dv)
    return colorsys.hsv_to_rgb(h, s, v)


def temperature(c: RGB, amount: float) -> RGB:
    """amount > 0 warmer (orange), < 0 cooler (blue)."""
    return clip_rgb((clamp01(c[0] + 0.10 * amount), clamp01(c[1] + 0.03 * amount), clamp01(c[2] - 0.10 * amount)))


def relative_luminance(c: RGB) -> float:
    """WCAG relative luminance for contrast decisions."""
    def lin(v: float) -> float:
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    return 0.2126 * lin(c[0]) + 0.7152 * lin(c[1]) + 0.0722 * lin(c[2])


def contrast_ratio(a: RGB, b: RGB) -> float:
    la, lb = relative_luminance(a), relative_luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def gradient_ramp(stops: list[RGB], n: int) -> np.ndarray:
    """Sample a multi-stop gradient at n evenly spaced positions → (n,3) float32."""
    stops = stops if len(stops) >= 2 else stops * 2
    arr = np.asarray(stops, dtype=np.float32)
    xs = np.linspace(0, len(arr) - 1, n)
    i0 = np.floor(xs).astype(int)
    i1 = np.minimum(i0 + 1, len(arr) - 1)
    f = (xs - i0)[:, None].astype(np.float32)
    return arr[i0] * (1 - f) + arr[i1] * f


def sample_ramp(stops: list[RGB], t: float) -> RGB:
    t = clamp01(t)
    if len(stops) == 1:
        return stops[0]
    x = t * (len(stops) - 1)
    i0 = int(np.floor(x))
    i1 = min(i0 + 1, len(stops) - 1)
    return mix(stops[i0], stops[i1], x - i0)
