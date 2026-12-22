"""Atmospheric and particle effects: rain, snow, lightning, fog, light rays, embers, petals,
bokeh, bubbles, lens flare, fireworks, shooting stars, butterflies, fire."""

from __future__ import annotations

import cv2
import numpy as np

from zero_image.procedural.noise import fbm, value_noise_2d
from zero_image.procedural.util import (
    RenderContext,
    clamp,
    ellipse_mask,
    glow,
    poly_mask,
    radial_mask,
)
from zero_image.rendering.color import mix


def draw_rain(ctx: RenderContext, intensity: float = 1.0) -> None:
    cv = ctx.canvas
    rng = ctx.sub_rng("rain")
    n = int(240 * intensity * ctx.detail * (cv.w / 512.0))
    for _ in range(n):
        x = rng.uniform(-0.05, 1.05)
        y = rng.uniform(-0.05, 1.0)
        ln = rng.uniform(0.025, 0.075) * (0.6 + 0.8 * rng.random())
        dx = ln * rng.uniform(0.18, 0.32)
        b = rng.uniform(0.15, 0.55)
        col = mix((0.80, 0.88, 1.0), ctx.palette.light, 0.3)
        cv.line(x, y, x + dx, y + ln, col, rng.uniform(0.0015, 0.0035), opacity=b)
    # mist veil
    yy = np.linspace(0, 1, cv.h, dtype=np.float32)[:, None]
    veil = np.exp(-(((yy - 0.72) / 0.3) ** 2)) * np.ones((1, cv.w), np.float32)
    cv.paint_mask((veil * 0.18).astype(np.float32), ctx.palette.fog, 0.5, "screen")


def draw_snow(ctx: RenderContext, intensity: float = 1.0) -> None:
    cv = ctx.canvas
    rng = ctx.sub_rng("snow")
    n = int(170 * intensity * ctx.detail * (cv.w / 512.0))
    for _ in range(n):
        x = rng.uniform(0, 1)
        y = rng.uniform(0, 1)
        depth = rng.random()
        r = 0.0018 + 0.007 * depth ** 2
        col = mix((1.0, 1.0, 1.0), ctx.palette.light, 0.2)
        cv.ellipse(x, y, r * cv.h / cv.w, r, col, opacity=0.35 + 0.55 * depth, feather=0.5 + depth)


def draw_lightning(ctx: RenderContext) -> None:
    cv = ctx.canvas
    pal = ctx.palette
    rng = ctx.sub_rng("lightning")
    sx = rng.uniform(0.25, 0.75)
    sy = rng.uniform(0.05, 0.2)
    ey = ctx.horizon * rng.uniform(0.7, 1.0)
    ex = sx + rng.uniform(-0.2, 0.2)
    pts = [(sx, sy)]
    steps = 9
    for i in range(1, steps + 1):
        t = i / steps
        pts.append((sx + (ex - sx) * t + rng.uniform(-0.05, 0.05), sy + (ey - sy) * t))
    bolt_col = (0.86, 0.9, 1.0)
    # glow first
    for k in range(3):
        m = np.zeros((cv.h, cv.w), dtype=np.uint8)
        p = np.round(np.asarray(pts) * [cv.w, cv.h]).astype(np.int32)
        cv2.polylines(m, [p], False, 255, max(2, int(cv.h * 0.012 * (3 - k))), lineType=cv2.LINE_AA)
        mm = cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), 3.0 + k * 4.0)
        cv.paint_mask(mm, bolt_col if k == 0 else (0.6, 0.65, 1.0), 0.8 if k == 0 else 0.4, "screen")
    # branches
    for _ in range(3):
        bi = int(rng.integers(2, len(pts) - 2))
        bx, by = pts[bi]
        bpts = [(bx, by)]
        for j in range(4):
            bx += rng.uniform(0.02, 0.06) * rng.choice([-1, 1])
            by += rng.uniform(0.03, 0.06)
            bpts.append((bx, by))
        cv.polyline(bpts, bolt_col, 0.004, opacity=0.8, mode="screen")
    # sky flash
    glow(cv, sx, sy + 0.1, 0.7, (0.75, 0.8, 1.0), 0.4, "screen", power=1.8)


def draw_fog(ctx: RenderContext, strength: float = 0.45, horizon_band: bool = True) -> None:
    cv, pal = ctx.canvas, ctx.palette
    rng = ctx.sub_rng("fog")
    n = fbm(rng, cv.h, cv.w, octaves=4, base=(4, 2), persistence=0.55)
    yy = np.linspace(0, 1, cv.h, dtype=np.float32)[:, None]
    if horizon_band:
        band = np.exp(-(((yy - (ctx.horizon + 0.02)) / 0.16) ** 2))
    else:
        band = np.clip((yy - 0.3) / 0.7, 0, 1)
    m = np.clip(n * 1.4 - 0.25, 0, 1) * band
    cv.paint_mask(m.astype(np.float32), pal.fog, strength, "screen")
    # foreground ground fog
    fg = np.clip((yy - 0.72) / 0.28, 0, 1) * np.clip(n * 1.2 - 0.1, 0, 1)
    cv.paint_mask(fg.astype(np.float32), pal.fog, strength * 0.5, "screen")


def draw_lightrays(ctx: RenderContext, strength: float = 0.4) -> None:
    cv = ctx.canvas
    rng = ctx.sub_rng("lightrays")
    sx, sy = ctx.light_pos
    col = mix(ctx.palette.sun_glow, ctx.palette.light, 0.4)
    for _ in range(int(7 * ctx.detail) + 3):
        ang = np.pi * 0.5 + rng.uniform(-0.9, 0.9) if sy < 0.5 else rng.uniform(0.2, 1.2)
        spread = rng.uniform(0.03, 0.09)
        length = rng.uniform(0.7, 1.4)
        p1 = (sx + np.cos(ang - spread) * length, sy + np.sin(ang - spread) * length)
        p2 = (sx + np.cos(ang + spread) * length, sy + np.sin(ang + spread) * length)
        m = poly_mask(cv, [(sx, sy), p1, p2], feather=18.0)
        cv.paint_mask(m * 0.5, col, strength * rng.uniform(0.4, 1.0), "screen")


def draw_embers(ctx: RenderContext, count: int | None = None) -> None:
    cv = ctx.canvas
    pal = ctx.palette
    rng = ctx.sub_rng("embers")
    n = count or int(60 * ctx.detail + 25)
    for _ in range(n):
        x = rng.uniform(0, 1)
        y = rng.uniform(0.15, 1.0)
        r = rng.uniform(0.002, 0.006)
        col = mix((1.0, 0.75, 0.3), pal.accent, rng.uniform(0, 0.6))
        cv.circle(x, y, r, col, opacity=rng.uniform(0.5, 0.95), mode="screen", feather=0.5)
        if rng.random() < 0.3:
            glow(cv, x, y, r * 8, col, 0.35, "screen", power=2.0)


def draw_petals(ctx: RenderContext, count: int | None = None) -> None:
    cv = ctx.canvas
    rng = ctx.sub_rng("petals")
    n = count or int(55 * ctx.detail + 20)
    for _ in range(n):
        x = rng.uniform(0, 1)
        y = rng.uniform(0, 1)
        r = rng.uniform(0.004, 0.011)
        col = rng.choice(np.array([(0.98, 0.72, 0.80), (0.99, 0.85, 0.88), (1.0, 0.95, 0.96), (0.95, 0.6, 0.7)], dtype=np.float32))
        cv.ellipse(x, y, r * cv.h / cv.w, r * 0.55, tuple(float(c) for c in col), angle=rng.uniform(0, 180), opacity=rng.uniform(0.6, 0.95), feather=0.6)


def draw_bokeh(ctx: RenderContext, count: int | None = None) -> None:
    cv = ctx.canvas
    pal = ctx.palette
    rng = ctx.sub_rng("bokeh")
    n = count or int(28 * ctx.detail + 12)
    for _ in range(n):
        x = rng.uniform(0, 1)
        y = rng.uniform(0, 1)
        r = rng.uniform(0.025, 0.085)
        col = rng.choice(np.array([pal.accent, pal.accent2, pal.sun_glow, pal.sky_horizon], dtype=np.float32))
        m = radial_mask(cv, x, y, r * cv.h / cv.w, r, power=0.6)
        ring = np.clip(radial_mask(cv, x, y, r * cv.h / cv.w, r, power=3.0) * 0.8, 0, 1)
        cv.paint_mask(np.clip(m * 0.6 + ring * 0.4, 0, 1).astype(np.float32), tuple(float(c) for c in col), rng.uniform(0.08, 0.22), "screen")


def draw_bubbles(ctx: RenderContext, count: int = 20) -> None:
    cv = ctx.canvas
    rng = ctx.sub_rng("bubbles")
    for _ in range(count):
        x = rng.uniform(0.05, 0.95)
        y = rng.uniform(0.05, 0.95)
        r = rng.uniform(0.012, 0.05)
        cv.ellipse_stroke(x, y, r * cv.h / cv.w, r, (0.85, 0.95, 1.0), max(0.0015, r * 0.08), opacity=0.5)
        cv.circle(x - r * 0.3, y - r * 0.3, r * 0.15, (1, 1, 1), 0.55, mode="screen")
        cv.paint_mask(radial_mask(cv, x, y, r * cv.h / cv.w, r, 1.5), (0.7, 0.9, 1.0), 0.08, "screen")


def draw_lensflare(ctx: RenderContext) -> None:
    cv = ctx.canvas
    pal = ctx.palette
    sx, sy = ctx.light_pos
    cx, cy = 0.5, 0.5
    glow(cv, sx, sy, 0.25, pal.sun_glow, 0.6, "screen", power=2.0)
    # anamorphic streak
    cv.line(max(0, sx - 0.35), sy, min(1, sx + 0.35), sy, pal.sun_glow, 0.006, opacity=0.5, mode="screen")
    # ghosts along the axis through centre
    for t, r, col in ((-0.25, 0.035, pal.accent2), (0.3, 0.05, pal.accent), (0.6, 0.025, pal.sun_glow), (0.95, 0.07, pal.accent2)):
        gx = sx + (cx - sx) * t * 2
        gy = sy + (cy - sy) * t * 2
        cv.circle(gx, gy, r, col, opacity=0.18, mode="screen", feather=2.0)
        cv.ellipse_stroke(gx, gy, r * cv.h / cv.w, r, col, 0.004, opacity=0.3)


def draw_fireworks(ctx: RenderContext) -> None:
    cv = ctx.canvas
    pal = ctx.palette
    rng = ctx.sub_rng("fireworks")
    for _ in range(3):
        cx = rng.uniform(0.2, 0.8)
        cy = rng.uniform(0.15, 0.5)
        col = rng.choice(np.array([pal.accent, pal.accent2, (1.0, 0.85, 0.4), (0.95, 0.4, 0.75)], dtype=np.float32))
        col = tuple(float(c) for c in col)
        n = 26
        for k in range(n):
            ang = 2 * np.pi * k / n + rng.uniform(-0.05, 0.05)
            r1 = rng.uniform(0.08, 0.16)
            r2 = r1 * rng.uniform(1.1, 1.4)
            cv.line(cx + np.cos(ang) * r1 * cv.h / cv.w, cy + np.sin(ang) * r1, cx + np.cos(ang) * r2 * cv.h / cv.w, cy + np.sin(ang) * r2,
                    col, 0.004, opacity=0.85, mode="screen")
            cv.circle(cx + np.cos(ang) * r2 * cv.h / cv.w, cy + np.sin(ang) * r2, 0.004, (1, 1, 1), 0.8, mode="screen")
        glow(cv, cx, cy, 0.2, col, 0.35, "screen")


def draw_shootingstar(ctx: RenderContext) -> None:
    cv = ctx.canvas
    rng = ctx.sub_rng("shooting")
    x, y = rng.uniform(0.2, 0.8), rng.uniform(0.05, 0.25)
    dx, dy = rng.uniform(0.15, 0.3), rng.uniform(0.06, 0.15)
    cv.polyline([(x, y), (x + dx, y + dy)], (0.95, 0.97, 1.0), 0.004, opacity=0.85, mode="screen")
    glow(cv, x, y, 0.06, (0.9, 0.95, 1.0), 0.7, "screen", power=2.0)


def draw_butterflies(ctx: RenderContext, count: int = 5) -> None:
    from zero_image.procedural.animals import _draw_butterfly

    rng = ctx.sub_rng("butterflies")
    pal = ctx.palette

    class _Fake:
        color = None
        kind = "butterfly"
        attributes: list[str] = []

    for _ in range(count):
        _draw_butterfly(ctx, _Fake(), rng.uniform(0.15, 0.85), rng.uniform(0.3, 0.8), rng.uniform(0.04, 0.075), rng)


def draw_fire(ctx: RenderContext, x: float = 0.5, y: float = 0.85, size: float = 0.3) -> None:
    cv = ctx.canvas
    rng = ctx.sub_rng("fire")
    for k, col, sc in ((0, (1.0, 0.4, 0.1), 1.0), (1, (1.0, 0.72, 0.25), 0.7), (2, (1.0, 0.95, 0.75), 0.42)):
        pts = []
        n = 9
        for i in range(n):
            t = i / (n - 1)
            ang = np.pi * t
            r = (0.5 + 0.12 * np.sin(t * 13 + k)) * size * sc
            pts.append((x - np.cos(ang) * r * 0.5 * cv.h / cv.w, y - np.sin(ang) * r))
        cv.polygon(pts, col, 0.85, mode="screen", feather=3.0)
    glow(cv, x, y - size * 0.4, size * 1.6, (1.0, 0.55, 0.2), 0.5, "screen")


def apply_effects(ctx: RenderContext) -> None:
    """Apply the scene's effect list in a sensible depth order (after scene, before finish)."""
    eff = list(ctx.spec.effects)
    if "stars" in eff and ctx.palette.darkness > 0.4:
        from zero_image.procedural.environment import draw_stars

        draw_stars(ctx, horizon=ctx.horizon if ctx.spec.environment not in ("space",) else 1.0)
    if "aurora" in eff:
        from zero_image.procedural.environment import draw_aurora

        draw_aurora(ctx, horizon=ctx.horizon)
    if "fog" in eff:
        draw_fog(ctx, 0.42)
    if "lightrays" in eff:
        draw_lightrays(ctx, 0.38)
    if "lensflare" in eff:
        draw_lensflare(ctx)
    if "bokeh" in eff:
        draw_bokeh(ctx)
    if "shootingstar" in eff:
        draw_shootingstar(ctx)
    if "lightning" in eff:
        draw_lightning(ctx)
    if "fireworks" in eff:
        draw_fireworks(ctx)
    if "butterflies" in eff:
        draw_butterflies(ctx)
    if "petals" in eff:
        draw_petals(ctx)
    if "embers" in eff:
        draw_embers(ctx)
    if "bubbles" in eff:
        draw_bubbles(ctx)
    if "snow" in eff:
        draw_snow(ctx, 1.0)
    if "rain" in eff:
        draw_rain(ctx, 1.0)
