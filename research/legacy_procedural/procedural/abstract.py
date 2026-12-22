"""Generative abstract artwork: geometric compositions, flow fields, mandalas, gradient meshes."""

from __future__ import annotations

import cv2
import numpy as np

from zero_image.procedural.noise import fbm, value_noise_2d
from zero_image.procedural.util import RenderContext, glow, poly_mask, radial_mask
from zero_image.rendering.color import adjust_hsv, mix, shade


def _palette_colors(ctx: RenderContext) -> list:
    p = ctx.palette
    cols = [p.accent, p.accent2, p.sun, p.sun_glow, p.sky_mid, p.sky_horizon, p.water_highlight, p.light]
    # ensure distinct accents from prompt
    if ctx.spec.accents:
        cols = list(ctx.spec.accents) + cols
    return cols


def _abstract_bg(ctx: RenderContext, dark: bool = False) -> None:
    cv, pal = ctx.canvas, ctx.palette
    if dark:
        cv.gradient([pal.sky_top, pal.sky_mid, pal.sky_horizon], "vertical")
    else:
        cv.gradient([mix(pal.sky_top, pal.shadow, 0.15), pal.sky_mid, pal.sky_horizon], "vertical")
    glow(cv, 0.3, 0.3, 0.7, pal.accent, 0.22, "screen", power=2.2)
    glow(cv, 0.75, 0.7, 0.7, pal.accent2, 0.22, "screen", power=2.2)


def _geometric(ctx: RenderContext) -> None:
    cv = ctx.canvas
    rng = ctx.sub_rng("abs_geo")
    pal = ctx.palette
    cols = _palette_colors(ctx)
    _abstract_bg(ctx, dark=pal.darkness > 0.5)
    n = int(14 + 8 * ctx.detail)
    for i in range(n):
        col = tuple(float(c) for c in cols[int(rng.integers(0, len(cols)))])
        mode = rng.choice(["normal", "normal", "normal", "multiply", "screen", "overlay"])
        op = rng.uniform(0.55, 0.92)
        kind = rng.choice(["circle", "ring", "rect", "tri", "half", "line", "dots"])
        cx, cy = rng.uniform(0.08, 0.92), rng.uniform(0.08, 0.92)
        if kind == "circle":
            r = rng.uniform(0.06, 0.26)
            cv.circle(cx, cy, r, col, op, mode)
        elif kind == "ring":
            r = rng.uniform(0.08, 0.24)
            cv.ellipse_stroke(cx, cy, r * cv.h / cv.w, r, col, rng.uniform(0.01, 0.04), opacity=op, mode=mode)
        elif kind == "rect":
            w, h = rng.uniform(0.12, 0.4), rng.uniform(0.12, 0.4)
            x0, y0 = min(max(0.02, cx - w / 2), 0.98 - w), min(max(0.02, cy - h / 2), 0.98 - h)
            if rng.random() < 0.5:
                cv.rect(x0, y0, x0 + w, y0 + h, col, op, mode)
            else:
                cv.rounded_rect(x0, y0, x0 + w, y0 + h, 0.04, col, op, mode)
        elif kind == "tri":
            r = rng.uniform(0.1, 0.26)
            a0 = rng.uniform(0, 2 * np.pi)
            pts = [(cx + np.cos(a0 + k * 2 * np.pi / 3) * r * cv.h / cv.w, cy + np.sin(a0 + k * 2 * np.pi / 3) * r) for k in range(3)]
            cv.polygon(pts, col, op, mode)
        elif kind == "half":
            r = rng.uniform(0.12, 0.3)
            a0 = rng.uniform(0, 2 * np.pi)
            pts = [(cx, cy)] + [(cx + np.cos(a0 + k * np.pi / 12) * r * cv.h / cv.w, cy + np.sin(a0 + k * np.pi / 12) * r) for k in range(13)]
            cv.polygon(pts, col, op, mode)
        elif kind == "line":
            ang = rng.uniform(0, np.pi)
            ln = rng.uniform(0.25, 0.6)
            cv.line(cx - np.cos(ang) * ln / 2, cy - np.sin(ang) * ln / 2, cx + np.cos(ang) * ln / 2, cy + np.sin(ang) * ln / 2,
                    col, rng.uniform(0.006, 0.03), opacity=op, mode=mode)
        else:  # dot grid
            for r in range(4):
                for c in range(4):
                    cv.circle(cx - 0.09 + c * 0.06, cy - 0.09 + r * 0.06, 0.016, col, op, mode)
    # subtle paper grain via noise
    n = fbm(rng, cv.h, cv.w, octaves=3, base=(6, 6))
    cv.paint_mask((n * 0.25).astype(np.float32), (0.5, 0.5, 0.5), 0.18, "softlight")


def _flow_field(ctx: RenderContext) -> None:
    cv = ctx.canvas
    rng = ctx.sub_rng("abs_flow")
    pal = ctx.palette
    _abstract_bg(ctx, dark=True)
    # noise field for direction
    field = fbm(rng, cv.h // 8, cv.w // 8, octaves=4, base=(3, 3), persistence=0.55)
    field = cv2.resize(field, (cv.w, cv.h), interpolation=cv2.INTER_CUBIC)
    cols = _palette_colors(ctx)
    n_lines = int(170 * ctx.detail + 60)
    for i in range(n_lines):
        x = rng.uniform(0, 1)
        y = rng.uniform(0, 1)
        col = tuple(float(c) for c in cols[int(rng.integers(0, len(cols)))])
        col = mix(col, (1, 1, 1), rng.uniform(0.0, 0.3))
        wdt = rng.uniform(0.0015, 0.006)
        pts = [(x, y)]
        steps = int(rng.integers(18, 44))
        step = 0.012
        for _ in range(steps):
            ix = min(cv.w - 1, max(0, int(x * cv.w)))
            iy = min(cv.h - 1, max(0, int(y * cv.h)))
            ang = field[iy, ix] * np.pi * 4.0 + i * 0.01
            x += np.cos(ang) * step
            y += np.sin(ang) * step
            if not (0 <= x <= 1 and 0 <= y <= 1):
                break
            pts.append((x, y))
        if len(pts) > 2:
            cv.polyline(pts, col, wdt, opacity=rng.uniform(0.35, 0.8), mode="screen" if rng.random() < 0.6 else "normal")
    # central glow
    glow(cv, 0.5, 0.5, 0.4, pal.accent2, 0.25, "screen", power=2.0)


def _mandala(ctx: RenderContext) -> None:
    cv = ctx.canvas
    rng = ctx.sub_rng("abs_mandala")
    pal = ctx.palette
    cols = _palette_colors(ctx)
    _abstract_bg(ctx, dark=True)
    cx, cy = 0.5, 0.5
    rings = int(5 + 2 * ctx.detail)
    for ring in range(rings):
        r = 0.08 + ring * 0.07
        petals = 6 + ring * 2
        col = tuple(float(c) for c in cols[ring % len(cols)])
        rot = rng.uniform(0, np.pi)
        for k in range(petals):
            ang = rot + 2 * np.pi * k / petals
            px = cx + np.cos(ang) * r * cv.h / cv.w
            py = cy + np.sin(ang) * r
            cv.ellipse(px, py, 0.03 * cv.h / cv.w + 0.01 * ring, 0.012 + 0.006 * ring, col,
                       angle=np.degrees(ang), opacity=0.7, mode="screen", feather=0.8)
        cv.ellipse_stroke(cx, cy, r * cv.h / cv.w, r, col, 0.004, opacity=0.5, mode="screen")
    for k in range(12):
        ang = k * np.pi / 6
        cv.line(cx, cy, cx + np.cos(ang) * 0.48 * cv.h / cv.w, cy + np.sin(ang) * 0.48, pal.sun, 0.003, opacity=0.3, mode="screen")
    glow(cv, cx, cy, 0.25, pal.sun_glow, 0.5, "screen")


def _particles(ctx: RenderContext) -> None:
    cv = ctx.canvas
    rng = ctx.sub_rng("abs_particles")
    pal = ctx.palette
    cols = _palette_colors(ctx)
    _abstract_bg(ctx, dark=True)
    for _ in range(int(45 * ctx.detail + 15)):
        x, y = rng.uniform(0, 1), rng.uniform(0, 1)
        r = rng.uniform(0.02, 0.12)
        col = tuple(float(c) for c in cols[int(rng.integers(0, len(cols)))])
        m = radial_mask(cv, x, y, r * cv.h / cv.w, r, power=1.6)
        cv.paint_mask(m.astype(np.float32), col, rng.uniform(0.2, 0.6), "screen")
        if rng.random() < 0.4:
            cv.ellipse_stroke(x, y, r * cv.h / cv.w, r, col, 0.004, opacity=0.35, mode="screen")


def _gradient_art(ctx: RenderContext) -> None:
    cv = ctx.canvas
    rng = ctx.sub_rng("abs_grad")
    pal = ctx.palette
    cols = _palette_colors(ctx)
    cv.gradient([pal.sky_top, pal.sky_mid, pal.sky_horizon], "vertical")
    for _ in range(int(10 * ctx.detail + 5)):
        x, y = rng.uniform(0, 1), rng.uniform(0, 1)
        r = rng.uniform(0.25, 0.7)
        col = tuple(float(c) for c in cols[int(rng.integers(0, len(cols)))])
        m = radial_mask(cv, x, y, r * cv.h / cv.w, r, power=1.3)
        cv.paint_mask(m.astype(np.float32), col, rng.uniform(0.25, 0.55), "screen")
    # a few crisp shapes to anchor the composition
    for _ in range(int(4 + 2 * ctx.detail)):
        col = tuple(float(c) for c in cols[int(rng.integers(0, len(cols)))])
        cx, cy = rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8)
        if rng.random() < 0.5:
            cv.circle(cx, cy, rng.uniform(0.05, 0.16), col, 0.85)
        else:
            cv.ellipse_stroke(cx, cy, rng.uniform(0.08, 0.2) * cv.h / cv.w, rng.uniform(0.08, 0.2), col, 0.012, opacity=0.8)


def render_abstract(ctx: RenderContext) -> None:
    """Render a complete generative abstract composition based on the prompt."""
    prompt = ctx.spec.prompt.lower()
    if any(k in prompt for k in ("flow", "swirl", "wave", "fluid", "marble", "liquify", "current", "wind")):
        _flow_field(ctx)
    elif any(k in prompt for k in ("mandala", "kaleidoscope", "spiral", "fractal", "symmetr", "radial")):
        _mandala(ctx)
    elif any(k in prompt for k in ("bokeh", "particles", "confetti", "dots", "lights", "sparkle", "stars")):
        _particles(ctx)
    elif any(k in prompt for k in ("geometric", "shapes", "triangle", "circle", "square", "bauhaus", "mondrian", "pattern", "lines", "op art")):
        _geometric(ctx)
    else:
        _gradient_art(ctx)
