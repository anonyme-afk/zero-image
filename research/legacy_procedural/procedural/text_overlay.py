"""Typography overlays (posters, titles, captions) rendered with Pillow."""

from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from zero_image.procedural.util import RenderContext
from zero_image.rendering.color import contrast_ratio, luminance, mix
from zero_image.text.scene_spec import TextOverlay

_FONT_CANDIDATES_BOLD = [
    "C:/Windows/Fonts/impact.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/segoeuib.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc",
]
_FONT_CANDIDATES_REG = [
    "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
]
_FONT_CANDIDATES_SERIF = [
    "C:/Windows/Fonts/georgiab.ttf", "C:/Windows/Fonts/timesbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
]


def _load_font(size: int, kind: str = "bold") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cands = {"bold": _FONT_CANDIDATES_BOLD, "regular": _FONT_CANDIDATES_REG, "serif": _FONT_CANDIDATES_SERIF}[kind]
    for path in cands:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:  # noqa: BLE001
                continue
    try:
        return ImageFont.load_default(size=size)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


def _draw_spaced_text(draw: ImageDraw.ImageDraw, xy, text: str, font, fill, spacing: int, anchor: str = "mm") -> None:
    """Draw text with letter spacing. anchor 'mm' centres the whole string at xy."""
    if spacing == 0:
        draw.text(xy, text, font=font, fill=fill, anchor=anchor)
        return
    # measure total width
    widths = [draw.textlength(ch, font=font) for ch in text]
    total = sum(widths) + spacing * (len(text) - 1)
    x, y = xy
    if anchor == "mm":
        x -= total / 2
    elif anchor == "rm":
        x -= total
    for ch, w in zip(text, widths):
        draw.text((x, y), ch, font=font, fill=fill, anchor="lm")
        x += w + spacing


def _text_width(draw, text, font, spacing=0) -> float:
    if spacing == 0:
        return draw.textlength(text, font=font)
    return sum(draw.textlength(ch, font=font) for ch in text) + spacing * max(0, len(text) - 1)


def _fit_font(draw, text: str, max_w: int, start_size: int, kind: str, spacing_ratio: float = 0.0, min_size: int = 10):
    size = max(start_size, min_size)
    for _ in range(14):
        font = _load_font(size, kind)
        spacing = int(size * spacing_ratio)
        if _text_width(draw, text, font, spacing) <= max_w or size <= min_size:
            return font, spacing, size
        size = int(size * 0.88)
    return _load_font(min_size, kind), 0, min_size


def draw_text_overlays(ctx: RenderContext) -> None:
    overlays: list[TextOverlay] = ctx.spec.text_overlays
    if not overlays:
        return
    cv = ctx.canvas
    w, h = cv.w, cv.h
    style = ctx.spec.style
    is_poster = ctx.spec.scene_type == "poster" or style == "poster"

    # background luminance in the text area decides ink colour
    arr = cv.rgb
    title_ov = next((o for o in overlays if o.style == "title"), overlays[0])
    others = [o for o in overlays if o is not title_ov]

    def _ink_for(y0: float, y1: float) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
        y0p, y1p = max(0, int(y0 * h)), min(h, int(y1 * h))
        if y1p <= y0p:
            y0p, y1p = 0, h
        mean_rgb = tuple(float(x) for x in arr[y0p:y1p].reshape(-1, 3).mean(axis=0))
        lum = luminance(mean_rgb)
        white = (255, 255, 255, 255)
        black = (18, 18, 22, 255)
        if contrast_ratio(mean_rgb, (1, 1, 1)) >= contrast_ratio(mean_rgb, (0.05, 0.05, 0.05)):
            ink, shadow = white, (0, 0, 0, 150)
        else:
            ink, shadow = black, (255, 255, 255, 120)
        if is_poster:
            # poster typography can use the palette accent if contrast permits
            acc = ctx.palette.accent
            if contrast_ratio(mean_rgb, acc) >= 3.0:
                ink = (int(acc[0] * 255), int(acc[1] * 255), int(acc[2] * 255), 255)
        return ink, shadow

    # ---- poster layout: bold centred title + subtitle + decorative rules ----------------
    if is_poster:
        ty = 0.5
        ink, shadow = _ink_for(0.3, 0.7)
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        title = title_ov.text.upper() if len(title_ov.text) <= 24 else title_ov.text
        start = int(h * 0.11 * title_ov.size)
        font, spacing, size = _fit_font(d, title, int(w * 0.84), start, "bold" if style != "poster" or True else "regular", spacing_ratio=0.04)
        y_px = int(ty * h)
        # shadow / offset for legibility
        _draw_spaced_text(d, (w / 2 + max(2, size // 22), y_px + max(2, size // 22)), title, font, shadow, spacing)
        _draw_spaced_text(d, (w / 2, y_px), title, font, ink, spacing)
        # accent rule
        rule_w = int(min(w * 0.5, _text_width(d, title, font, spacing) * 0.9))
        ry = y_px + int(size * 0.72)
        acc = ctx.palette.accent
        d.rectangle([w / 2 - rule_w / 2, ry, w / 2 + rule_w / 2, ry + max(2, int(h * 0.006))],
                    fill=(int(acc[0] * 255), int(acc[1] * 255), int(acc[2] * 255), 235))
        if others:
            sub = others[0].text
            sfont, sspacing, ssize = _fit_font(d, sub, int(w * 0.8), int(h * 0.036), "regular", spacing_ratio=0.18)
            sy = ry + int(ssize * 1.6) + int(h * 0.012)
            _draw_spaced_text(d, (w / 2, sy), sub, sfont, ink, sspacing)
        layer = np.asarray(img, dtype=np.float32) / 255.0
        cv.paint_rgb(layer[..., :3], layer[..., 3], 1.0, "normal")
        return

    # ---- non-poster: title/caption at requested positions -----------------------------
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for ov in overlays:
        text = ov.text
        if ov.style == "title":
            start = int(h * 0.075 * ov.size)
            font, spacing, size = _fit_font(d, text, int(w * 0.86), start, "bold", spacing_ratio=0.02)
            y = {"top": 0.14, "bottom": 0.86, "top_left": 0.14, "bottom_left": 0.86}.get(ov.position, 0.86) * h
            ink, shadow = _ink_for(max(0, y / h - 0.08), min(1, y / h + 0.08))
            _draw_spaced_text(d, (w / 2 + 2, y + 2), text, font, shadow, spacing)
            _draw_spaced_text(d, (w / 2, y), text, font, ink, spacing)
        else:
            start = int(h * 0.032 * ov.size)
            font, spacing, size = _fit_font(d, text, int(w * 0.8), start, "regular", spacing_ratio=0.1)
            y = 0.93 * h if ov.position in ("bottom", "bottom_left") else 0.9 * h
            ink, shadow = _ink_for(max(0, y / h - 0.05), min(1, y / h + 0.05))
            _draw_spaced_text(d, (w / 2 + 1, y + 1), text, font, shadow, spacing)
            _draw_spaced_text(d, (w / 2, y), text, font, ink, spacing)
    layer = np.asarray(img, dtype=np.float32) / 255.0
    cv.paint_rgb(layer[..., :3], layer[..., 3], 1.0, "normal")
