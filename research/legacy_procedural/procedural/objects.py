"""Object generators: vehicles, product/prop objects, food, celestial and fantasy items."""

from __future__ import annotations

import numpy as np

from zero_image.procedural.util import (
    RenderContext,
    clamp,
    glow,
    light_gradient,
    mask_gradient,
    mask_gradient_h,
    poly_mask,
    radial_mask,
    soft_shadow,
    smooth_closed_blob,
)
from zero_image.rendering.color import RGB, adjust_hsv, mix, shade


def _base(obj, default: RGB) -> RGB:
    if obj is not None and obj.color is not None:
        return obj.color
    return default


def _spec_highlight(cv, cx, cy, rx, ry, color, opacity=0.6):
    m = radial_mask(cv, cx, cy, rx, ry, power=2.0)
    cv.paint_mask(m.astype(np.float32), color, opacity, "screen")


# --------------------------------------------------------------------- vehicles
def _wheel(cv, ctx, cx, cy, r, rng):
    pal = ctx.palette
    cv.circle(cx, cy, r, (0.07, 0.07, 0.08), 0.99)
    cv.circle(cx, cy, r * 0.62, (0.55, 0.57, 0.62), 0.98)
    cv.circle(cx, cy, r * 0.35, (0.28, 0.3, 0.34), 0.98)
    for k in range(5):
        a = k * 2 * np.pi / 5 + 0.3
        cv.line(cx, cy, cx + np.cos(a) * r * 0.55 * cv.h / cv.w, cy + np.sin(a) * r * 0.55, (0.78, 0.8, 0.84), r * 0.1, opacity=0.8)
    cv.circle(cx - r * 0.18, cy - r * 0.18, r * 0.12, (1, 1, 1), 0.5, mode="screen")


def _car(ctx: RenderContext, obj, x, y, h, rng, style_name: str = "car") -> None:
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.78, 0.12, 0.12) if style_name != "taxi" else (0.95, 0.78, 0.15))
    if "taxi" in style_name:
        base = (0.95, 0.78, 0.15)
    if "vintage" in style_name or "classic" in style_name:
        base = (0.25, 0.4, 0.3) if obj.color is None else base
    light, dark = light_gradient(base, pal, 0.35)
    d = 1 if rng.random() < 0.5 else -1
    W = h * 2.35
    sports = "sport" in style_name or "super" in style_name or "race" in style_name or "muscle" in style_name
    suv = "suv" in style_name or "jeep" in style_name or "pickup" in style_name
    body_h = h * (0.42 if not sports else 0.36)
    body_bot = y - h * 0.12
    body_top = body_bot - body_h
    soft_shadow(cv, x, y + h * 0.01, W * 0.46, h * 0.08, 0.45, pal.shadow)
    # lower body
    pts = [(x - W * 0.48, body_bot), (x - W * 0.50, body_top + body_h * 0.35), (x - W * 0.36, body_top + body_h * 0.12),
           (x - W * 0.22, body_top), (x + W * 0.22, body_top), (x + W * 0.36, body_top + body_h * 0.12),
           (x + W * 0.50, body_top + body_h * 0.35), (x + W * 0.48, body_bot)]
    if sports:
        pts = [(x - W * 0.48, body_bot), (x - W * 0.50, body_top + body_h * 0.45), (x - W * 0.30, body_top + body_h * 0.18),
               (x - W * 0.05, body_top + body_h * 0.05), (x + W * 0.12, body_top + body_h * 0.08), (x + W * 0.36, body_top + body_h * 0.28),
               (x + W * 0.50, body_top + body_h * 0.5), (x + W * 0.47, body_bot)]
    m = poly_mask(cv, pts, feather=0.9)
    mask_gradient(cv, m, light, dark, 0.99)
    # cabin
    cab_h = h * (0.30 if not suv else 0.42)
    cab_top = body_top - cab_h
    cab_pts = [(x - W * 0.24, body_top + 0.002), (x - W * 0.14, cab_top), (x + W * 0.10, cab_top), (x + W * 0.24, body_top + 0.002)]
    cm = poly_mask(cv, cab_pts, feather=0.8)
    mask_gradient(cv, cm, mix(light, (1, 1, 1), 0.15), mix(base, dark, 0.2), 0.99)
    # windows
    win_pts = [(x - W * 0.19, body_top - h * 0.015), (x - W * 0.115, cab_top + cab_h * 0.18), (x - W * 0.01, cab_top + cab_h * 0.18), (x - W * 0.01, body_top - h * 0.015)]
    cv.polygon(win_pts, mix(pal.sky_horizon, pal.shadow, 0.45), 0.92, feather=0.6)
    win_pts2 = [(x + W * 0.015, body_top - h * 0.015), (x + W * 0.015, cab_top + cab_h * 0.18), (x + W * 0.09, cab_top + cab_h * 0.18), (x + W * 0.18, body_top - h * 0.015)]
    cv.polygon(win_pts2, mix(pal.sky_horizon, pal.shadow, 0.45), 0.92, feather=0.6)
    cv.line(x - W * 0.005, body_top, x - W * 0.005, cab_top + cab_h * 0.1, dark, h * 0.022, opacity=0.8)
    # body highlight streak
    cv.polyline([(x - W * 0.4, body_top + body_h * 0.25), (x + W * 0.35, body_top + body_h * 0.18)], mix(light, (1, 1, 1), 0.35), h * 0.035, opacity=0.45)
    # wheels
    wr = h * 0.24
    for wx in (x - W * 0.29, x + W * 0.29):
        cv.circle(wx, y - wr * 0.82, wr * 1.12, mix(dark, pal.shadow, 0.4), 0.9)  # arch
        _wheel(cv, ctx, wx, y - wr * 0.82, wr, rng)
    # lights
    light_col = (1.0, 0.95, 0.8) if pal.darkness > 0.3 else (1.0, 0.98, 0.9)
    cv.ellipse(x + d * W * 0.455, body_top + body_h * 0.55, W * 0.035, h * 0.06, light_col, 0.98, feather=0.7)
    if pal.darkness > 0.3:
        glow(cv, x + d * W * 0.455, body_top + body_h * 0.55, h * 0.3, light_col, 0.6, "screen")
    cv.ellipse(x - d * W * 0.46, body_top + body_h * 0.55, W * 0.025, h * 0.05, (0.95, 0.15, 0.12), 0.95, feather=0.7)
    if pal.darkness > 0.3:
        glow(cv, x - d * W * 0.46, body_top + body_h * 0.55, h * 0.2, (1.0, 0.2, 0.15), 0.5, "screen")
    # grille
    cv.rect(x + d * W * 0.42, body_top + body_h * 0.62, x + d * W * 0.48, body_bot - h * 0.05, (0.12, 0.12, 0.14), 0.85, feather=0.5)
    if "taxi" in style_name:
        cv.rect(x - W * 0.06, cab_top - h * 0.07, x + W * 0.06, cab_top, (0.1, 0.1, 0.1), 0.95)
        cv.rect(x - W * 0.045, cab_top - h * 0.06, x + W * 0.045, cab_top - h * 0.012, (1.0, 0.9, 0.4), 0.9, mode="screen")


def _truck(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.2, 0.35, 0.65))
    light, dark = light_gradient(base, pal, 0.3)
    d = 1 if rng.random() < 0.5 else -1
    W = h * 2.9
    soft_shadow(cv, x, y + h * 0.01, W * 0.45, h * 0.08, 0.45, pal.shadow)
    # trailer
    cv.rounded_rect(x - d * W * 0.06, y - h * 0.82, x - d * W * 0.48, y - h * 0.16, h * 0.03, mix((0.85, 0.86, 0.88), base, 0.25), 0.98)
    for k in range(4):
        cv.line(x - d * W * 0.1, y - h * (0.72 - k * 0.13), x - d * W * 0.46, y - h * (0.72 - k * 0.13), mix(base, pal.shadow, 0.5), h * 0.012, opacity=0.3)
    # cab
    cv.rounded_rect(x + d * W * 0.12, y - h * 0.72, x + d * W * 0.46, y - h * 0.14, h * 0.04, base, 0.98)
    cv.polygon([(x + d * W * 0.14, y - h * 0.72), (x + d * W * 0.2, y - h * 0.92), (x + d * W * 0.4, y - h * 0.92), (x + d * W * 0.45, y - h * 0.72)], mix(base, light, 0.2), 0.98)
    cv.polygon([(x + d * W * 0.19, y - h * 0.74), (x + d * W * 0.23, y - h * 0.88), (x + d * W * 0.33, y - h * 0.88), (x + d * W * 0.33, y - h * 0.74)], mix(pal.sky_horizon, pal.shadow, 0.45), 0.9)
    wr = h * 0.2
    for wx in (x - d * W * 0.36, x - d * W * 0.24, x + d * W * 0.34):
        _wheel(cv, ctx, wx, y - wr * 0.9, wr, rng)


def _bus(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.95, 0.78, 0.15))
    light, dark = light_gradient(base, pal, 0.3)
    W = h * 2.6
    soft_shadow(cv, x, y + h * 0.01, W * 0.46, h * 0.08, 0.45, pal.shadow)
    m = poly_mask(cv, [(x - W * 0.48, y - h * 0.1), (x - W * 0.48, y - h * 0.75), (x - W * 0.42, y - h * 0.95), (x + W * 0.42, y - h * 0.95),
                       (x + W * 0.48, y - h * 0.75), (x + W * 0.48, y - h * 0.1)], feather=0.9)
    mask_gradient(cv, m, light, dark, 0.98)
    # windows band
    cv.rounded_rect(x - W * 0.44, y - h * 0.82, x + W * 0.42, y - h * 0.5, h * 0.03, mix(pal.sky_horizon, pal.shadow, 0.5), 0.9)
    for k in range(5):
        wx = x - W * 0.42 + k * W * 0.17
        cv.line(wx + W * 0.15, y - h * 0.82, wx + W * 0.15, y - h * 0.5, base, h * 0.025, opacity=0.9)
    wr = h * 0.2
    for wx in (x - W * 0.28, x + W * 0.28):
        _wheel(cv, ctx, wx, y - wr * 0.9, wr, rng)


def _motorcycle(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.12, 0.12, 0.14))
    light, dark = light_gradient(base, pal, 0.35)
    W = h * 1.7
    soft_shadow(cv, x, y + h * 0.01, W * 0.42, h * 0.06, 0.4, pal.shadow)
    wr = h * 0.27
    for wx in (x - W * 0.36, x + W * 0.36):
        _wheel(cv, ctx, wx, y - wr * 0.95, wr, rng)
    cv.polyline([(x - W * 0.36, y - wr * 0.95), (x - W * 0.05, y - h * 0.5), (x + W * 0.1, y - h * 0.42), (x + W * 0.36, y - wr * 0.95)], dark, h * 0.06)
    cv.polygon([(x - W * 0.2, y - h * 0.55), (x + W * 0.12, y - h * 0.52), (x + W * 0.2, y - h * 0.64), (x - W * 0.12, y - h * 0.68)], base, 0.98, feather=0.8)
    cv.rounded_rect(x - W * 0.2, y - h * 0.72, x + W * 0.02, y - h * 0.62, h * 0.05, (0.1, 0.1, 0.1), 0.98)
    cv.polyline([(x + W * 0.3, y - h * 0.78), (x + W * 0.36, y - wr * 0.95)], dark, h * 0.045)
    cv.line(x + W * 0.22, y - h * 0.8, x + W * 0.4, y - h * 0.8, (0.2, 0.2, 0.22), h * 0.03)
    cv.ellipse(x + W * 0.34, y - h * 0.68, h * 0.05, h * 0.06, (1.0, 0.95, 0.75), 0.95)


def _bicycle(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.1, 0.4, 0.75))
    W = h * 1.8
    wr = h * 0.28
    soft_shadow(cv, x, y + h * 0.01, W * 0.4, h * 0.05, 0.35, pal.shadow)
    for wx in (x - W * 0.36, x + W * 0.36):
        cv.ellipse_stroke(wx, y - wr * 0.98, wr * cv.h / cv.w, wr, (0.1, 0.1, 0.12), h * 0.035)
        cv.circle(wx, y - wr * 0.98, wr * 0.12, (0.4, 0.42, 0.46), 0.95)
        for k in range(6):
            a = k * np.pi / 6
            cv.line(wx - np.cos(a) * wr * cv.h / cv.w, y - wr * 0.98 - np.sin(a) * wr, wx + np.cos(a) * wr * cv.h / cv.w, y - wr * 0.98 + np.sin(a) * wr, (0.6, 0.62, 0.66), h * 0.006, opacity=0.5)
    cv.polyline([(x - W * 0.36, y - wr * 0.98), (x - W * 0.05, y - h * 0.45), (x - W * 0.16, y - h * 0.75), (x - W * 0.22, y - h * 0.8)], base, h * 0.035)
    cv.polyline([(x - W * 0.05, y - h * 0.45), (x + W * 0.22, y - h * 0.5), (x + W * 0.36, y - wr * 0.98)], base, h * 0.035)
    cv.polyline([(x - W * 0.16, y - h * 0.75), (x + W * 0.22, y - h * 0.5)], base, h * 0.03)
    cv.line(x + W * 0.2, y - h * 0.52, x + W * 0.24, y - h * 0.8, (0.2, 0.2, 0.22), h * 0.03)
    cv.line(x + W * 0.14, y - h * 0.8, x + W * 0.34, y - h * 0.8, (0.15, 0.15, 0.17), h * 0.03)
    cv.rounded_rect(x - W * 0.2, y - h * 0.82, x - W * 0.06, y - h * 0.76, h * 0.03, (0.12, 0.1, 0.1), 0.95)


def _train(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.2, 0.2, 0.24))
    light, dark = light_gradient(base, pal, 0.3)
    W = h * 2.6
    soft_shadow(cv, x, y + h * 0.01, W * 0.46, h * 0.07, 0.45, pal.shadow)
    # boiler
    cv.rounded_rect(x - W * 0.46, y - h * 0.62, x + W * 0.28, y - h * 0.16, h * 0.1, base, 0.98)
    cv.rounded_rect(x - W * 0.46, y - h * 0.62, x + W * 0.28, y - h * 0.5, h * 0.05, mix(base, light, 0.4), 0.6)
    # cab
    cv.rounded_rect(x + W * 0.16, y - h * 0.85, x + W * 0.44, y - h * 0.16, h * 0.03, mix(base, pal.accent, 0.3), 0.98)
    cv.rect(x + W * 0.22, y - h * 0.76, x + W * 0.38, y - h * 0.5, mix(pal.sky_horizon, pal.shadow, 0.45), 0.9)
    cv.polygon([(x + W * 0.14, y - h * 0.85), (x + W * 0.48, y - h * 0.85), (x + W * 0.44, y - h * 0.92), (x + W * 0.2, y - h * 0.92)], dark, 0.98)
    # chimney
    cv.rect(x - W * 0.36, y - h * 0.88, x - W * 0.28, y - h * 0.6, dark, 0.98)
    cv.rect(x - W * 0.38, y - h * 0.92, x - W * 0.26, y - h * 0.86, base, 0.98)
    # dome
    cv.ellipse(x - W * 0.02, y - h * 0.62, W * 0.05, h * 0.07, mix(base, light, 0.3), 0.98)
    # cowcatcher
    cv.polygon([(x - W * 0.46, y - h * 0.16), (x - W * 0.56, y - h * 0.02), (x - W * 0.44, y - h * 0.02)], (0.5, 0.2, 0.2), 0.95)
    # wheels
    for k in range(3):
        wx = x - W * 0.3 + k * W * 0.16
        _wheel(cv, ctx, wx, y - h * 0.15, h * 0.15, rng)
    _wheel(cv, ctx, x + W * 0.32, y - h * 0.14, h * 0.13, rng)
    # steam
    for k in range(5):
        cv.circle(x - W * 0.32 + k * 0.03, y - h * (0.98 + k * 0.12), h * (0.05 + k * 0.03), (0.92, 0.92, 0.95), 0.35 - k * 0.05, feather=3.0)
    # light
    cv.circle(x - W * 0.45, y - h * 0.52, h * 0.05, (1.0, 0.9, 0.6), 0.95)
    if pal.darkness > 0.3:
        glow(cv, x - W * 0.45, y - h * 0.52, h * 0.3, (1.0, 0.9, 0.6), 0.55, "screen")


def _rocket(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.9, 0.9, 0.93))
    light, dark = light_gradient(base, pal, 0.3)
    accent = pal.accent
    w = h * 0.34
    # flame
    flame_len = h * rng.uniform(0.35, 0.5)
    cv.polygon([(x - w * 0.35, y - h * 0.06), (x, y + flame_len), (x + w * 0.35, y - h * 0.06)], (1.0, 0.65, 0.2), 0.85, mode="screen", feather=4.0)
    cv.polygon([(x - w * 0.2, y - h * 0.06), (x, y + flame_len * 0.6), (x + w * 0.2, y - h * 0.06)], (1.0, 0.95, 0.7), 0.85, mode="screen", feather=3.0)
    glow(cv, x, y + flame_len * 0.3, h * 0.5, (1.0, 0.6, 0.25), 0.45, "screen")
    # fins
    for side in (-1, 1):
        cv.polygon([(x + side * w * 0.45, y - h * 0.34), (x + side * w * 0.95, y - h * 0.02), (x + side * w * 0.45, y - h * 0.12)], accent, 0.97, feather=0.8)
    # body
    m = poly_mask(cv, [(x - w * 0.45, y - h * 0.08), (x - w * 0.5, y - h * 0.62), (x - w * 0.3, y - h * 0.86), (x, y - h * 0.98),
                       (x + w * 0.3, y - h * 0.86), (x + w * 0.5, y - h * 0.62), (x + w * 0.45, y - h * 0.08)], feather=0.9)
    mask_gradient_h(cv, m, light, dark, 0.99)
    # stripes
    cv.polygon([(x - w * 0.47, y - h * 0.5), (x + w * 0.47, y - h * 0.5), (x + w * 0.45, y - h * 0.38), (x - w * 0.45, y - h * 0.38)], accent, 0.9, feather=0.6)
    cv.polygon([(x - w * 0.42, y - h * 0.2), (x + w * 0.42, y - h * 0.2), (x + w * 0.44, y - h * 0.12), (x - w * 0.44, y - h * 0.12)], accent, 0.9, feather=0.6)
    # window
    cv.circle(x, y - h * 0.66, w * 0.22, mix(pal.sky_horizon, pal.shadow, 0.3), 0.98)
    cv.ellipse_stroke(x, y - h * 0.66, w * 0.22 * cv.h / cv.w, w * 0.22, (0.6, 0.62, 0.68), h * 0.025)
    cv.circle(x - w * 0.07, y - h * 0.68, w * 0.07, (1, 1, 1), 0.5, mode="screen")
    # nozzle
    cv.polygon([(x - w * 0.3, y - h * 0.08), (x + w * 0.3, y - h * 0.08), (x + w * 0.36, y - h * 0.02), (x - w * 0.36, y - h * 0.02)], (0.3, 0.3, 0.34), 0.98)


def _ufo(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    cy = y - h * 0.55
    glow(cv, x, cy + h * 0.1, h * 0.8, pal.accent2, 0.4, "screen")
    # beam
    beam = poly_mask(cv, [(x - h * 0.2 * cv.h / cv.w, cy + h * 0.12), (x + h * 0.2 * cv.h / cv.w, cy + h * 0.12), (x + h * 0.45, y + h * 0.1), (x - h * 0.45, y + h * 0.1)], feather=14.0)
    cv.paint_mask(beam * 0.4, pal.accent2, 0.35, "screen")
    # saucer
    cv.ellipse(x, cy, h * 0.5 * cv.h / cv.w, h * 0.14, (0.62, 0.66, 0.72), 0.98, feather=1.0)
    cv.ellipse(x, cy - h * 0.03, h * 0.5 * cv.h / cv.w, h * 0.07, (0.8, 0.84, 0.9), 0.7, feather=1.5)
    # dome
    cv.ellipse(x, cy - h * 0.12, h * 0.22 * cv.h / cv.w, h * 0.16, (0.55, 0.85, 0.95), 0.75, feather=1.5)
    cv.circle(x - h * 0.05 * cv.h / cv.w, cy - h * 0.17, h * 0.03, (1, 1, 1), 0.6, mode="screen")
    # lights
    for k in range(7):
        lx = x - h * 0.36 + k * h * 0.12
        col = pal.accent if k % 2 else pal.accent2
        cv.circle(lx, cy + h * 0.05, h * 0.028, col, 0.95, mode="screen")
        glow(cv, lx, cy + h * 0.05, h * 0.1, col, 0.5, "screen")


def _ship(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    subtype = (obj.extra.get("subtype") or "").lower() if obj is not None else ""
    base = _base(obj, (0.45, 0.3, 0.18))
    light, dark = light_gradient(base, pal, 0.3)
    W = h * 2.0
    sailboat = any(k in subtype for k in ("sail", "galleon", "pirate", "frigate", "yacht", "sloop"))
    # hull
    hull = [(x - W * 0.45, y - h * 0.28), (x - W * 0.36, y), (x + W * 0.36, y), (x + W * 0.48, y - h * 0.34),
            (x + W * 0.42, y - h * 0.28), (x + W * 0.2, y - h * 0.22), (x - W * 0.2, y - h * 0.22)]
    hm = poly_mask(cv, hull, feather=0.9)
    mask_gradient(cv, hm, light, dark, 0.98)
    cv.polyline([(x - W * 0.42, y - h * 0.2), (x + W * 0.4, y - h * 0.24)], mix(light, (1, 1, 1), 0.3), h * 0.025, opacity=0.5)
    # reflection / wake
    for k in range(3):
        cv.ellipse(x, y + h * 0.02 + k * h * 0.02, W * (0.42 - 0.08 * k), h * 0.018, pal.water_highlight, 0.25 - k * 0.06, mode="screen")
    if sailboat:
        masts = [(x - W * 0.08, h * 0.78), (x + W * 0.18, h * 0.55)] if "galleon" in subtype or "pirate" in subtype or "frigate" in subtype else [(x, h * 0.85)]
        for mx, mh in masts:
            cv.line(mx, y - h * 0.24, mx, y - h * 0.24 - h * mh, mix((0.35, 0.25, 0.15), pal.shadow, 0.2), h * 0.035)
            # sail
            sail_col = (0.95, 0.93, 0.88) if "pirate" not in subtype else (0.85, 0.82, 0.75)
            sw = h * 0.42
            cv.polygon([(mx + h * 0.02, y - h * 0.24 - h * mh + h * 0.05), (mx + sw, y - h * 0.24 - h * mh * 0.28), (mx + h * 0.02, y - h * 0.24 - h * 0.32)], sail_col, 0.95, feather=1.0)
            cv.polygon([(mx - h * 0.02, y - h * 0.24 - h * mh + h * 0.1), (mx - sw * 0.7, y - h * 0.24 - h * mh * 0.35), (mx - h * 0.02, y - h * 0.24 - h * 0.34)], mix(sail_col, pal.shadow, 0.15), 0.93, feather=1.0)
            # flag
            cv.polygon([(mx, y - h * 0.24 - h * mh), (mx + h * 0.1, y - h * 0.24 - h * mh + h * 0.04), (mx, y - h * 0.24 - h * mh + h * 0.08)], pal.accent, 0.95)
        if "pirate" in subtype:
            # skull flag hint
            cv.circle(mx + h * 0.04, y - h * 0.24 - h * mh + h * 0.04, h * 0.015, (1, 1, 1), 0.8)
    else:
        # cabin / funnel
        cv.rect(x - W * 0.12, y - h * 0.5, x + W * 0.14, y - h * 0.24, (0.88, 0.88, 0.9), 0.98)
        for k in range(3):
            cv.rect(x - W * 0.08 + k * W * 0.07, y - h * 0.44, x - W * 0.04 + k * W * 0.07, y - h * 0.38, (0.25, 0.35, 0.45), 0.9)
        cv.rect(x - W * 0.06, y - h * 0.72, x + W * 0.04, y - h * 0.48, (0.75, 0.25, 0.2), 0.97)
        for k in range(3):
            cv.circle(x - W * 0.01 - k * h * 0.03, y - h * (0.78 + k * 0.08), h * (0.04 + k * 0.02), (0.9, 0.9, 0.92), 0.3 - k * 0.06, feather=3.0)


def _airplane(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.92, 0.93, 0.95))
    light, dark = light_gradient(base, pal, 0.3)
    W = h * 2.4
    cy = y - h * 0.5
    # wings
    cv.polygon([(x - W * 0.1, cy - h * 0.02), (x + W * 0.1, cy - h * 0.02), (x + W * 0.38, cy + h * 0.18), (x - W * 0.3, cy + h * 0.18)], mix(base, dark, 0.25), 0.96, feather=0.9)
    # fuselage
    m = poly_mask(cv, [(x - W * 0.42, cy), (x - W * 0.3, cy - h * 0.1), (x + W * 0.3, cy - h * 0.1), (x + W * 0.46, cy + h * 0.02),
                       (x + W * 0.3, cy + h * 0.1), (x - W * 0.3, cy + h * 0.08)], feather=0.9)
    mask_gradient(cv, m, light, dark, 0.98)
    # tail
    cv.polygon([(x - W * 0.4, cy - h * 0.02), (x - W * 0.5, cy - h * 0.26), (x - W * 0.32, cy - h * 0.08)], base, 0.97, feather=0.8)
    cv.polygon([(x - W * 0.44, cy), (x - W * 0.56, cy - h * 0.02), (x - W * 0.4, cy + h * 0.06)], base, 0.95)
    # windows
    for k in range(7):
        cv.ellipse(x - W * 0.24 + k * W * 0.075, cy - h * 0.02, W * 0.018, h * 0.022, (0.2, 0.3, 0.42), 0.9)
    # stripe
    cv.polyline([(x - W * 0.4, cy + h * 0.05), (x + W * 0.4, cy + h * 0.06)], pal.accent, h * 0.03, opacity=0.85)


def _balloon(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.85, 0.25, 0.2))
    light, dark = light_gradient(base, pal, 0.3)
    cy = y - h * 0.66
    r = h * 0.32
    # envelope
    env = smooth_closed_blob(x, cy, r * cv.h / cv.w, r, n=24)
    cv.polygon(env, base, 0.98, feather=1.0)
    # gores (stripes)
    for k in (-0.6, -0.2, 0.2, 0.6):
        cv.polyline([(x + k * r * 0.6 * cv.h / cv.w, cy - r * 0.96), (x + k * r * 1.05 * cv.h / cv.w, cy), (x + k * r * 0.35 * cv.h / cv.w, cy + r * 0.95)],
                    mix(base, pal.accent if k > 0 else (1, 1, 1), 0.45), h * 0.04, opacity=0.6)
    cv.ellipse(x - r * 0.3, cy - r * 0.35, r * 0.5 * cv.h / cv.w, r * 0.3, light, 0.35, mode="screen", feather=3.0)
    # ropes
    for k in (-1, 0, 1):
        cv.line(x + k * r * 0.35 * cv.h / cv.w, cy + r * 0.92, x + k * h * 0.05, y - h * 0.14, (0.3, 0.25, 0.2), h * 0.01, opacity=0.8)
    # basket
    cv.rounded_rect(x - h * 0.075, y - h * 0.14, x + h * 0.075, y, h * 0.02, (0.5, 0.35, 0.2), 0.98)


def _kite(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.9, 0.3, 0.2))
    cy = y - h * 0.62
    pts = [(x, cy - h * 0.32), (x + h * 0.24 * cv.h / cv.w, cy), (x, cy + h * 0.3), (x - h * 0.24 * cv.h / cv.w, cy)]
    cv.polygon(pts, base, 0.97, feather=0.8)
    cv.line(pts[0][0], pts[0][1], pts[2][0], pts[2][1], mix(base, (0, 0, 0), 0.3), h * 0.02, opacity=0.6)
    cv.line(pts[3][0], pts[3][1], pts[1][0], pts[1][1], mix(base, (0, 0, 0), 0.3), h * 0.02, opacity=0.6)
    # tail
    tpts = [(x, cy + h * 0.3), (x + h * 0.08, cy + h * 0.42), (x - h * 0.05, cy + h * 0.52), (x + h * 0.05, cy + h * 0.62)]
    cv.polyline(tpts, (0.4, 0.3, 0.25), h * 0.012, opacity=0.8)
    for k in (1, 2, 3):
        cv.polygon([(tpts[k][0] - h * 0.03, tpts[k][1] - h * 0.02), (tpts[k][0] + h * 0.03, tpts[k][1]), (tpts[k][0] - h * 0.03, tpts[k][1] + h * 0.02)], pal.accent2, 0.9)


def draw_vehicle(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    kind = obj.kind
    subtype = (obj.extra.get("subtype") or "").lower()
    if kind == "car":
        _car(ctx, obj, x, y, h, rng, subtype)
    elif kind == "truck":
        _truck(ctx, obj, x, y, h, rng)
    elif kind == "bus":
        _bus(ctx, obj, x, y, h, rng)
    elif kind == "motorcycle":
        _motorcycle(ctx, obj, x, y, h, rng)
    elif kind == "bicycle":
        _bicycle(ctx, obj, x, y, h, rng)
    elif kind == "train":
        _train(ctx, obj, x, y, h, rng)
    elif kind == "rocket":
        if "ufo" in subtype or "saucer" in subtype:
            _ufo(ctx, obj, x, y, h, rng)
        else:
            _rocket(ctx, obj, x, y, h, rng)
    elif kind == "ship" or kind == "boat":
        _ship(ctx, obj, x, y, h, rng)
    elif kind == "airplane":
        _airplane(ctx, obj, x, y, h, rng)
    elif kind == "balloon":
        _balloon(ctx, obj, x, y, h, rng)
    elif kind == "kite":
        _kite(ctx, obj, x, y, h, rng)
    else:
        _car(ctx, obj, x, y, h, rng, subtype)


# ------------------------------------------------------------------ prop objects
def draw_bottle(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.2, 0.55, 0.35))
    glass = "glass" in (set(obj.attributes) if obj is not None else set()) or base[2] > base[0]
    light, dark = light_gradient(base, pal, 0.35)
    soft_shadow(cv, x, y + h * 0.01, h * 0.26, h * 0.04, 0.4, pal.shadow)
    w = h * 0.30
    # body
    body_pts = [(x - w * 0.5, y), (x - w * 0.55, y - h * 0.55), (x - w * 0.35, y - h * 0.66), (x - w * 0.16, y - h * 0.72),
                (x - w * 0.16, y - h * 0.86), (x + w * 0.16, y - h * 0.86), (x + w * 0.16, y - h * 0.72),
                (x + w * 0.35, y - h * 0.66), (x + w * 0.55, y - h * 0.55), (x + w * 0.5, y)]
    m = poly_mask(cv, body_pts, feather=0.8)
    mask_gradient_h(cv, m, light, dark, 0.95 if glass else 0.99)
    # liquid / label
    cv.rounded_rect(x - w * 0.42, y - h * 0.42, x + w * 0.42, y - h * 0.08, h * 0.02, mix(base, (1, 1, 1), 0.55), 0.85)
    cv.rect(x - w * 0.2, y - h * 0.34, x + w * 0.2, y - h * 0.2, mix(pal.accent, (0, 0, 0), 0.15), 0.75, feather=0.5)
    # cap
    cv.rounded_rect(x - w * 0.2, y - h * 0.98, x + w * 0.2, y - h * 0.85, h * 0.02, (0.85, 0.7, 0.3), 0.98)
    # highlight
    cv.polyline([(x - w * 0.34, y - h * 0.52), (x - w * 0.38, y - h * 0.12)], (1, 1, 1), h * 0.03, opacity=0.55, mode="screen")
    cv.polyline([(x + w * 0.32, y - h * 0.5), (x + w * 0.34, y - h * 0.16)], (1, 1, 1), h * 0.015, opacity=0.35, mode="screen")


def draw_mug(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.92, 0.9, 0.86))
    if obj is not None and obj.kind == "mug" and obj.extra.get("subtype") in ("coffee", "tea", "cappuccino", "latte", "espresso"):
        # coffee cup with saucer
        soft_shadow(cv, x, y + h * 0.01, h * 0.5, h * 0.05, 0.35, pal.shadow)
        cv.ellipse(x, y - h * 0.03, h * 0.5 * cv.h / cv.w, h * 0.08, mix(base, pal.shadow, 0.15), 0.98)
        cup = [(x - h * 0.32, y - h * 0.12), (x - h * 0.28, y - h * 0.72), (x + h * 0.28, y - h * 0.72), (x + h * 0.32, y - h * 0.12)]
        cm = poly_mask(cv, cup, feather=0.8)
        light, dark = light_gradient(base, pal, 0.25)
        mask_gradient_h(cv, cm, light, dark, 0.98)
        cv.ellipse(x, y - h * 0.72, h * 0.28 * cv.h / cv.w, h * 0.08, (0.35, 0.2, 0.1), 0.98)
        cv.ellipse(x - h * 0.05, y - h * 0.74, h * 0.14 * cv.h / cv.w, h * 0.035, (0.75, 0.55, 0.35), 0.6, feather=1.5)
        cv.ellipse_stroke(x + h * 0.32, y - h * 0.42, h * 0.13 * cv.h / cv.w, h * 0.16, base, h * 0.05)
        # steam
        for k in range(3):
            sx = x + (k - 1) * h * 0.12
            pts = [(sx, y - h * 0.82), (sx + h * 0.04, y - h * 0.95), (sx - h * 0.02, y - h * 1.08)]
            cv.polyline(pts, (1, 1, 1), h * 0.025, opacity=0.35, mode="screen")
        return
    light, dark = light_gradient(base, pal, 0.28)
    soft_shadow(cv, x, y + h * 0.01, h * 0.32, h * 0.04, 0.4, pal.shadow)
    w = h * 0.62
    # handle
    cv.ellipse_stroke(x + w * 0.46, y - h * 0.46, h * 0.2 * cv.h / cv.w, h * 0.24, mix(base, dark, 0.15), h * 0.09)
    m = poly_mask(cv, [(x - w * 0.5, y - h * 0.86), (x + w * 0.5, y - h * 0.86), (x + w * 0.45, y), (x - w * 0.45, y)], feather=0.8)
    mask_gradient_h(cv, m, light, dark, 0.99)
    cv.ellipse(x, y - h * 0.86, w * 0.5 * cv.h / cv.w, h * 0.08, (0.25, 0.16, 0.1), 0.95)
    cv.polyline([(x - w * 0.36, y - h * 0.7), (x - w * 0.34, y - h * 0.12)], (1, 1, 1), h * 0.04, opacity=0.4, mode="screen")


def draw_vase(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.75, 0.78, 0.85))
    light, dark = light_gradient(base, pal, 0.3)
    soft_shadow(cv, x, y + h * 0.01, h * 0.3, h * 0.045, 0.4, pal.shadow)
    pts = []
    for i in range(25):
        t = i / 24
        ang = np.pi * t
        # vase profile: narrow base, wide body, narrow neck, flared lip
        prof = 0.22 + 0.28 * np.sin(ang) ** 0.8
        if t > 0.72:
            prof = 0.14 + 0.1 * (1 - t) / 0.28
        if t < 0.12:
            prof = 0.16 + (prof - 0.16) * t / 0.12
        pts.append((x - np.cos(ang) * prof * h * cv.h / cv.w, y - np.sin(ang) * h))
    m = poly_mask(cv, pts, feather=0.8)
    mask_gradient_h(cv, m, light, dark, 0.98)
    cv.polyline([(x - h * 0.2 * cv.h / cv.w, y - h * 0.55), (x - h * 0.16 * cv.h / cv.w, y - h * 0.2)], (1, 1, 1), h * 0.035, opacity=0.45, mode="screen")
    cv.ellipse(x, y - h, h * 0.14 * cv.h / cv.w, h * 0.03, dark, 0.9)
    # decorative band
    cv.polyline([(x - h * 0.28 * cv.h / cv.w, y - h * 0.45), (x, y - h * 0.4), (x + h * 0.28 * cv.h / cv.w, y - h * 0.45)], pal.accent, h * 0.03, opacity=0.6)


def draw_book(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.55, 0.22, 0.16))
    light, dark = light_gradient(base, pal, 0.3)
    soft_shadow(cv, x, y + h * 0.01, h * 0.42, h * 0.04, 0.4, pal.shadow)
    # lying open book
    w = h * 0.9
    cv.polygon([(x - w * 0.5, y), (x - w * 0.5, y - h * 0.55), (x, y - h * 0.45), (x, y + h * 0.03)], mix((0.95, 0.93, 0.86), pal.shadow, 0.12), 0.98, feather=0.7)
    cv.polygon([(x + w * 0.5, y), (x + w * 0.5, y - h * 0.55), (x, y - h * 0.45), (x, y + h * 0.03)], mix((0.93, 0.91, 0.84), pal.shadow, 0.2), 0.98, feather=0.7)
    cv.polygon([(x - w * 0.55, y - h * 0.02), (x - w * 0.55, y - h * 0.62), (x, y - h * 0.5), (x, y + h * 0.05)], base, 0.98, feather=0.8)
    cv.polygon([(x + w * 0.55, y - h * 0.02), (x + w * 0.55, y - h * 0.62), (x, y - h * 0.5), (x, y + h * 0.05)], mix(base, dark, 0.2), 0.98, feather=0.8)
    # page lines
    for k in range(4):
        yy = y - h * (0.42 - k * 0.08)
        cv.line(x - w * 0.42, yy, x - w * 0.08, yy + h * 0.04, (0.55, 0.52, 0.48), h * 0.012, opacity=0.5)
        cv.line(x + w * 0.08, yy + h * 0.04, x + w * 0.42, yy, (0.55, 0.52, 0.48), h * 0.012, opacity=0.5)


def draw_lamp(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    subtype = (obj.extra.get("subtype") or "").lower()
    base = _base(obj, (0.85, 0.7, 0.35))
    light, dark = light_gradient(base, pal, 0.3)
    night = pal.darkness > 0.35
    if "lantern" in subtype:
        soft_shadow(cv, x, y + h * 0.01, h * 0.18, h * 0.03, 0.35, pal.shadow)
        cv.ellipse_stroke(x, y - h * 0.92, h * 0.12 * cv.h / cv.w, h * 0.1, (0.25, 0.22, 0.2), h * 0.03)
        cv.rounded_rect(x - h * 0.16, y - h * 0.84, x + h * 0.16, y - h * 0.3, h * 0.02, (0.2, 0.18, 0.16), 0.98)
        cv.rounded_rect(x - h * 0.12, y - h * 0.8, x + h * 0.12, y - h * 0.34, h * 0.02, (1.0, 0.82, 0.45), 0.95, mode="normal")
        cv.rounded_rect(x - h * 0.14, y - h * 0.3, x + h * 0.14, y - h * 0.2, h * 0.02, (0.2, 0.18, 0.16), 0.98)
        cv.rounded_rect(x - h * 0.2, y - h * 0.88, x + h * 0.2, y - h * 0.8, h * 0.02, (0.2, 0.18, 0.16), 0.98)
        glow(cv, x, y - h * 0.57, h * 0.55, (1.0, 0.8, 0.45), 0.55, "screen")
        return
    # street lamp
    if "street" in subtype:
        cv.rect(x - h * 0.03, y - h * 0.88, x + h * 0.03, y, (0.14, 0.14, 0.16), 0.98)
        cv.polyline([(x, y - h * 0.88), (x + h * 0.1, y - h * 0.95), (x + h * 0.2, y - h * 0.92)], (0.14, 0.14, 0.16), h * 0.03)
        cv.ellipse(x + h * 0.2, y - h * 0.88, h * 0.07, h * 0.035, (1.0, 0.9, 0.6), 0.98)
        glow(cv, x + h * 0.2, y - h * 0.86, h * 0.5, (1.0, 0.85, 0.5), 0.6, "screen")
        return
    # table lamp
    soft_shadow(cv, x, y + h * 0.01, h * 0.3, h * 0.04, 0.35, pal.shadow)
    cv.ellipse(x, y - h * 0.02, h * 0.2 * cv.h / cv.w, h * 0.04, mix(base, dark, 0.3), 0.98)
    cv.polyline([(x, y - h * 0.04), (x, y - h * 0.55)], mix(base, dark, 0.2), h * 0.04)
    shade_pts = [(x - h * 0.14, y - h * 0.55), (x - h * 0.28, y - h * 0.92), (x + h * 0.28, y - h * 0.92), (x + h * 0.14, y - h * 0.55)]
    sm = poly_mask(cv, shade_pts, feather=0.8)
    l, d = light_gradient((0.98, 0.88, 0.65), pal, 0.25)
    mask_gradient_h(cv, sm, l, d, 0.98)
    glow(cv, x, y - h * 0.55, h * 0.5, (1.0, 0.85, 0.5), 0.4, "screen")


def draw_candle(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.95, 0.9, 0.78))
    soft_shadow(cv, x, y + h * 0.01, h * 0.2, h * 0.03, 0.35, pal.shadow)
    cv.ellipse(x, y - h * 0.02, h * 0.2 * cv.h / cv.w, h * 0.05, (0.75, 0.62, 0.3), 0.98)
    cv.rounded_rect(x - h * 0.1, y - h * 0.68, x + h * 0.1, y - h * 0.04, h * 0.02, base, 0.98)
    cv.rounded_rect(x - h * 0.07, y - h * 0.7, x + h * 0.03, y - h * 0.6, h * 0.02, mix(base, (1, 1, 1), 0.5), 0.5)
    cv.line(x, y - h * 0.68, x, y - h * 0.74, (0.15, 0.12, 0.1), h * 0.012)
    # flame
    fl = [(x, y - h * 0.92), (x + h * 0.055, y - h * 0.78), (x, y - h * 0.72), (x - h * 0.055, y - h * 0.78)]
    cv.polygon(fl, (1.0, 0.75, 0.25), 0.95, mode="screen", feather=1.5)
    cv.ellipse(x, y - h * 0.79, h * 0.02, h * 0.05, (1.0, 0.95, 0.8), 0.9, mode="screen", feather=1.0)
    glow(cv, x, y - h * 0.8, h * 0.45, (1.0, 0.75, 0.35), 0.55, "screen")


def draw_clock(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.82, 0.66, 0.3))
    light, dark = light_gradient(base, pal, 0.3)
    soft_shadow(cv, x, y + h * 0.01, h * 0.22, h * 0.03, 0.35, pal.shadow)
    if "hourglass" in (obj.extra.get("subtype") or ""):
        cv.rect(x - h * 0.2, y - h * 0.04, x + h * 0.2, y, (0.4, 0.28, 0.16), 0.98)
        cv.rect(x - h * 0.2, y - h, x + h * 0.2, y - h * 0.96, (0.4, 0.28, 0.16), 0.98)
        cv.polygon([(x - h * 0.16, y - h * 0.96), (x + h * 0.16, y - h * 0.96), (x, y - h * 0.52)], (0.8, 0.9, 0.95), 0.5, feather=1.0)
        cv.polygon([(x - h * 0.16, y - h * 0.04), (x + h * 0.16, y - h * 0.04), (x, y - h * 0.48)], (0.8, 0.9, 0.95), 0.5, feather=1.0)
        cv.polygon([(x - h * 0.12, y - h * 0.08), (x + h * 0.12, y - h * 0.08), (x, y - h * 0.26)], (0.9, 0.75, 0.4), 0.9)
        return
    # pocket watch / clock face
    cv.circle(x, y - h * 0.5, h * 0.44, base, 0.98, feather=1.0)
    cv.circle(x, y - h * 0.5, h * 0.36, (0.96, 0.94, 0.88), 0.98)
    cv.ellipse_stroke(x, y - h * 0.5, h * 0.44 * cv.h / cv.w, h * 0.44, mix(base, dark, 0.2), h * 0.05)
    for k in range(12):
        a = k * 2 * np.pi / 12
        r0, r1 = h * 0.28, h * 0.33
        cv.line(x + np.sin(a) * r0 * cv.h / cv.w, y - h * 0.5 - np.cos(a) * r0, x + np.sin(a) * r1 * cv.h / cv.w, y - h * 0.5 - np.cos(a) * r1, (0.2, 0.18, 0.16), h * 0.018)
    cv.line(x, y - h * 0.5, x + h * 0.12, y - h * 0.58, (0.15, 0.13, 0.12), h * 0.03)
    cv.line(x, y - h * 0.5, x - h * 0.05, y - h * 0.72, (0.15, 0.13, 0.12), h * 0.022)
    cv.circle(x, y - h * 0.5, h * 0.03, (0.6, 0.45, 0.15), 0.98)
    cv.ellipse_stroke(x, y - h * 0.98, h * 0.07 * cv.h / cv.w, h * 0.06, base, h * 0.03)


def draw_camera(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.12, 0.12, 0.14))
    light, dark = light_gradient(base, pal, 0.35)
    soft_shadow(cv, x, y + h * 0.01, h * 0.4, h * 0.04, 0.4, pal.shadow)
    w = h * 0.85
    cv.rounded_rect(x - w * 0.5, y - h * 0.72, x + w * 0.5, y - h * 0.02, h * 0.08, base, 0.98)
    cv.rounded_rect(x - w * 0.5, y - h * 0.72, x + w * 0.5, y - h * 0.62, h * 0.06, mix(base, light, 0.4), 0.8)
    cv.rounded_rect(x - w * 0.22, y - h * 0.86, x + w * 0.05, y - h * 0.7, h * 0.04, base, 0.98)
    # lens
    cv.circle(x, y - h * 0.38, h * 0.24, (0.25, 0.26, 0.3), 0.98)
    cv.circle(x, y - h * 0.38, h * 0.19, (0.1, 0.12, 0.18), 0.98)
    cv.circle(x, y - h * 0.38, h * 0.11, (0.25, 0.35, 0.5), 0.9)
    cv.circle(x - h * 0.06, y - h * 0.44, h * 0.045, (1, 1, 1), 0.7, mode="screen")
    cv.circle(x + h * 0.05, y - h * 0.33, h * 0.025, (0.6, 0.85, 1.0), 0.6, mode="screen")
    # flash + button
    cv.rounded_rect(x + w * 0.28, y - h * 0.66, x + w * 0.44, y - h * 0.52, h * 0.02, (0.85, 0.85, 0.88), 0.9)
    cv.circle(x - w * 0.36, y - h * 0.68, h * 0.04, (0.8, 0.2, 0.2), 0.95)


def draw_phone(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.1, 0.1, 0.12))
    soft_shadow(cv, x, y + h * 0.01, h * 0.25, h * 0.03, 0.4, pal.shadow)
    w = h * 0.5
    cv.rounded_rect(x - w * 0.5, y - h, x + w * 0.5, y, h * 0.1, base, 0.98)
    scr = [(x - w * 0.42, y - h * 0.93), (x + w * 0.42, y - h * 0.93), (x + w * 0.42, y - h * 0.08), (x - w * 0.42, y - h * 0.08)]
    sm = poly_mask(cv, scr, feather=0.5)
    mask_gradient(cv, sm, pal.sky_mid, pal.accent, 0.95)
    cv.ellipse(x - w * 0.15, y - h * 0.68, w * 0.22, h * 0.12, (1, 1, 1), 0.25, mode="screen", feather=2.0)
    cv.rounded_rect(x - w * 0.12, y - h * 0.05, x + w * 0.12, y - h * 0.03, h * 0.02, (0.3, 0.3, 0.34), 0.9)


def draw_laptop(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.75, 0.77, 0.8))
    light, dark = light_gradient(base, pal, 0.25)
    soft_shadow(cv, x, y + h * 0.01, h * 0.55, h * 0.04, 0.4, pal.shadow)
    w = h * 1.4
    # base
    cv.polygon([(x - w * 0.5, y), (x - w * 0.44, y - h * 0.14), (x + w * 0.44, y - h * 0.14), (x + w * 0.5, y)], base, 0.98, feather=0.7)
    cv.polygon([(x - w * 0.36, y - h * 0.05), (x - w * 0.34, y - h * 0.11), (x + w * 0.34, y - h * 0.11), (x + w * 0.36, y - h * 0.05)], mix(base, dark, 0.35), 0.85)
    # screen
    cv.rounded_rect(x - w * 0.4, y - h * 0.9, x + w * 0.4, y - h * 0.14, h * 0.03, base, 0.98)
    sm = poly_mask(cv, [(x - w * 0.36, y - h * 0.85), (x + w * 0.36, y - h * 0.85), (x + w * 0.36, y - h * 0.2), (x - w * 0.36, y - h * 0.2)], feather=0.5)
    arr = np.zeros((cv.h, cv.w, 3), np.float32)
    from zero_image.rendering.color import gradient_ramp
    ramp = gradient_ramp([pal.sky_top, pal.accent2, pal.accent], cv.h)[:, None, :]
    arr[:] = ramp
    cv.paint_mask(sm, arr, 0.92)


def draw_headphones(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.12, 0.12, 0.14))
    light, dark = light_gradient(base, pal, 0.4)
    soft_shadow(cv, x, y + h * 0.01, h * 0.36, h * 0.04, 0.35, pal.shadow)
    cv.ellipse_stroke(x, y - h * 0.52, h * 0.32 * cv.h / cv.w, h * 0.42, base, h * 0.09)
    for side in (-1, 1):
        cv.rounded_rect(x + side * h * 0.32 * cv.h / cv.w - h * 0.09, y - h * 0.5, x + side * h * 0.32 * cv.h / cv.w + h * 0.09, y - h * 0.08, h * 0.06, base, 0.98)
        cv.rounded_rect(x + side * h * 0.30 * cv.h / cv.w - h * 0.05, y - h * 0.44, x + side * h * 0.30 * cv.h / cv.w + h * 0.05, y - h * 0.14, h * 0.05, mix(base, pal.accent, 0.35), 0.95)
        cv.ellipse_stroke(x + side * h * 0.32 * cv.h / cv.w, y - h * 0.29, h * 0.075 * cv.h / cv.w, h * 0.19, mix(base, light, 0.3), h * 0.025)


def draw_sneaker(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.95, 0.95, 0.96))
    light, dark = light_gradient(base, pal, 0.3)
    soft_shadow(cv, x, y + h * 0.01, h * 0.55, h * 0.05, 0.4, pal.shadow)
    w = h * 1.5
    # sole
    cv.rounded_rect(x - w * 0.5, y - h * 0.16, x + w * 0.5, y, h * 0.08, (0.95, 0.95, 0.95), 0.98)
    cv.rect(x - w * 0.5, y - h * 0.04, x + w * 0.5, y, mix(pal.accent, (0, 0, 0), 0.2), 0.95)
    # upper
    pts = [(x - w * 0.46, y - h * 0.15), (x - w * 0.42, y - h * 0.52), (x - w * 0.2, y - h * 0.72), (x + w * 0.02, y - h * 0.62),
           (x + w * 0.14, y - h * 0.42), (x + w * 0.44, y - h * 0.34), (x + w * 0.48, y - h * 0.15)]
    m = poly_mask(cv, pts, feather=0.8)
    mask_gradient(cv, m, light, dark, 0.98)
    # swoosh stripe
    cv.polyline([(x - w * 0.3, y - h * 0.28), (x, y - h * 0.42), (x + w * 0.32, y - h * 0.38)], pal.accent, h * 0.06, opacity=0.9)
    # laces
    for k in range(4):
        lx = x - w * 0.12 + k * w * 0.06
        cv.line(lx, y - h * 0.66 + k * h * 0.035, lx + w * 0.07, y - h * 0.58 + k * h * 0.035, (0.3, 0.3, 0.34), h * 0.022)
    cv.ellipse(x + w * 0.36, y - h * 0.3, w * 0.1, h * 0.1, mix(base, dark, 0.2), 0.9, feather=1.0)


def draw_hat(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.3, 0.2, 0.15))
    light, dark = light_gradient(base, pal, 0.3)
    subtype = (obj.extra.get("subtype") or "").lower()
    soft_shadow(cv, x, y + h * 0.01, h * 0.4, h * 0.04, 0.35, pal.shadow)
    if "crown" in subtype or "tiara" in subtype:
        gold = (0.95, 0.78, 0.25)
        pts = [(x - h * 0.38, y - h * 0.08), (x - h * 0.4, y - h * 0.58), (x - h * 0.22, y - h * 0.34), (x - h * 0.1, y - h * 0.78),
               (x, y - h * 0.42), (x + h * 0.1, y - h * 0.78), (x + h * 0.22, y - h * 0.34), (x + h * 0.4, y - h * 0.58), (x + h * 0.38, y - h * 0.08)]
        m = poly_mask(cv, pts, feather=0.8)
        mask_gradient(cv, m, mix(gold, (1, 1, 1), 0.3), mix(gold, (0.5, 0.3, 0.1), 0.4), 0.98)
        cv.rect(x - h * 0.38, y - h * 0.18, x + h * 0.38, y - h * 0.06, mix(gold, (0.5, 0.3, 0.1), 0.35), 0.95)
        for k, col in ((-0.2, (0.85, 0.15, 0.2)), (0.0, (0.2, 0.5, 0.9)), (0.2, (0.2, 0.75, 0.4))):
            cv.circle(x + k * h * cv.h / cv.w, y - h * 0.26, h * 0.04, col, 0.95)
        return
    # brim + crown
    cv.ellipse(x, y - h * 0.1, h * 0.5 * cv.h / cv.w, h * 0.09, base, 0.98, feather=0.9)
    crown = [(x - h * 0.24, y - h * 0.14), (x - h * 0.22, y - h * 0.52), (x - h * 0.1, y - h * 0.68), (x + h * 0.1, y - h * 0.68),
             (x + h * 0.22, y - h * 0.52), (x + h * 0.24, y - h * 0.14)]
    m = poly_mask(cv, crown, feather=0.8)
    mask_gradient_h(cv, m, light, dark, 0.98)
    cv.rect(x - h * 0.24, y - h * 0.24, x + h * 0.24, y - h * 0.15, pal.accent, 0.9)


def draw_sword(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.82, 0.85, 0.9))
    light, dark = light_gradient(base, pal, 0.3)
    subtype = (obj.extra.get("subtype") or "").lower()
    soft_shadow(cv, x, y + h * 0.01, h * 0.25, h * 0.03, 0.35, pal.shadow)
    if any(k in subtype for k in ("shield", "armor", "armour")):
        cv.ellipse(x, y - h * 0.5, h * 0.38 * cv.h / cv.w, h * 0.45, base, 0.98, feather=0.9)
        cv.ellipse_stroke(x, y - h * 0.5, h * 0.38 * cv.h / cv.w, h * 0.45, mix(pal.accent, (0.6, 0.5, 0.2), 0.5), h * 0.05)
        cv.polygon([(x, y - h * 0.85), (x + h * 0.1 * cv.h / cv.w, y - h * 0.5), (x, y - h * 0.15), (x - h * 0.1 * cv.h / cv.w, y - h * 0.5)], pal.accent, 0.85)
        return
    if "staff" in subtype or "wand" in subtype or "spear" in subtype:
        cv.line(x, y, x, y - h, (0.42, 0.3, 0.18), h * 0.035)
        cv.circle(x, y - h * 0.96, h * 0.09, pal.accent2, 0.98)
        glow(cv, x, y - h * 0.96, h * 0.4, pal.accent2, 0.65, "screen")
        return
    # sword pointing up
    blade = [(x, y - h), (x + h * 0.06 * cv.h / cv.w, y - h * 0.82), (x + h * 0.06 * cv.h / cv.w, y - h * 0.28), (x - h * 0.06 * cv.h / cv.w, y - h * 0.28), (x - h * 0.06 * cv.h / cv.w, y - h * 0.82)]
    m = poly_mask(cv, blade, feather=0.6)
    mask_gradient_h(cv, m, light, dark, 0.98)
    cv.line(x, y - h * 0.95, x, y - h * 0.3, (1, 1, 1), h * 0.015, opacity=0.6)
    cv.polyline([(x - h * 0.2 * cv.h / cv.w, y - h * 0.26), (x + h * 0.2 * cv.h / cv.w, y - h * 0.26)], mix((0.85, 0.68, 0.25), pal.shadow, 0.2), h * 0.05)
    cv.rect(x - h * 0.03, y - h * 0.24, x + h * 0.03, y - h * 0.06, (0.35, 0.22, 0.12), 0.98)
    cv.circle(x, y - h * 0.03, h * 0.045, (0.85, 0.68, 0.25), 0.98)


def draw_chest(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.5, 0.32, 0.16))
    light, dark = light_gradient(base, pal, 0.3)
    soft_shadow(cv, x, y + h * 0.01, h * 0.5, h * 0.05, 0.4, pal.shadow)
    w = h * 1.15
    cv.rounded_rect(x - w * 0.5, y - h * 0.58, x + w * 0.5, y, h * 0.05, base, 0.98)
    # lid
    lid_pts = [(x - w * 0.5, y - h * 0.56), (x - w * 0.5, y - h * 0.78), (x - w * 0.36, y - h * 0.95), (x + w * 0.36, y - h * 0.95), (x + w * 0.5, y - h * 0.78), (x + w * 0.5, y - h * 0.56)]
    lm = poly_mask(cv, lid_pts, feather=0.8)
    mask_gradient(cv, lm, light, dark, 0.98)
    # bands
    for bx in (-0.32, 0.32):
        cv.rect(x + bx * w - w * 0.04, y - h * 0.95, x + bx * w + w * 0.04, y, mix((0.8, 0.66, 0.25), pal.shadow, 0.2), 0.95)
    cv.rect(x - w * 0.5, y - h * 0.6, x + w * 0.5, y - h * 0.54, mix((0.8, 0.66, 0.25), pal.shadow, 0.2), 0.95)
    cv.rounded_rect(x - w * 0.06, y - h * 0.62, x + w * 0.06, y - h * 0.46, h * 0.02, (0.95, 0.8, 0.3), 0.98)
    # glow if open/treasure
    if pal.darkness > 0.4 or "treasure" in (obj.extra.get("subtype") or ""):
        glow(cv, x, y - h * 0.55, h * 0.5, (1.0, 0.85, 0.4), 0.3, "screen")


def draw_key(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.9, 0.75, 0.3))
    light, dark = light_gradient(base, pal, 0.3)
    soft_shadow(cv, x, y + h * 0.01, h * 0.3, h * 0.03, 0.35, pal.shadow)
    cv.ellipse_stroke(x - h * 0.25 * cv.h / cv.w, y - h * 0.66, h * 0.2 * cv.h / cv.w, h * 0.2, mix(base, (1, 1, 1), 0.2), h * 0.09)
    cv.polyline([(x - h * 0.08 * cv.h / cv.w, y - h * 0.56), (x + h * 0.35 * cv.h / cv.w, y - h * 0.18)], base, h * 0.08)
    for k in range(2):
        kx = x + h * (0.18 + 0.08 * k) * cv.h / cv.w
        ky = y - h * (0.3 - 0.08 * k)
        cv.line(kx, ky, kx + h * 0.06 * cv.h / cv.w, ky + h * 0.06, base, h * 0.06)


def draw_umbrella(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.85, 0.2, 0.25))
    light, dark = light_gradient(base, pal, 0.3)
    soft_shadow(cv, x, y + h * 0.01, h * 0.2, h * 0.03, 0.3, pal.shadow)
    cv.line(x, y, x, y - h * 0.8, (0.3, 0.28, 0.26), h * 0.03)
    cv.ellipse_stroke(x, y, h * 0.09 * cv.h / cv.w, h * 0.1, (0.3, 0.28, 0.26), h * 0.03)
    # canopy
    pts = [(x - h * 0.6 * cv.h / cv.w, y - h * 0.62)]
    for i in range(1, 12):
        a = np.pi + i * np.pi / 11
        pts.append((x + np.cos(a) * h * 0.6 * cv.h / cv.w, y - h * 0.62 + np.sin(a) * h * 0.36))
    pts += [(x + h * 0.6 * cv.h / cv.w, y - h * 0.62), (x + h * 0.4 * cv.h / cv.w, y - h * 0.7), (x, y - h * 0.84), (x - h * 0.4 * cv.h / cv.w, y - h * 0.7)]
    m = poly_mask(cv, pts, feather=0.8)
    mask_gradient_h(cv, m, light, dark, 0.98)
    for k in (-0.3, 0.0, 0.3):
        cv.polyline([(x, y - h * 0.84), (x + k * h * cv.h / cv.w, y - h * 0.62)], dark, h * 0.015, opacity=0.6)


def draw_guitar(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.65, 0.42, 0.2))
    light, dark = light_gradient(base, pal, 0.3)
    soft_shadow(cv, x, y + h * 0.01, h * 0.25, h * 0.03, 0.35, pal.shadow)
    cv.ellipse(x, y - h * 0.3, h * 0.28 * cv.h / cv.w, h * 0.3, base, 0.98, feather=0.9)
    cv.ellipse(x, y - h * 0.58, h * 0.22 * cv.h / cv.w, h * 0.22, base, 0.98, feather=0.9)
    cv.circle(x, y - h * 0.44, h * 0.085, (0.15, 0.1, 0.07), 0.98)
    cv.rect(x - h * 0.045, y - h, x + h * 0.045, y - h * 0.7, (0.35, 0.22, 0.12), 0.98)
    cv.rect(x - h * 0.07, y - h, x + h * 0.07, y - h * 0.92, (0.25, 0.16, 0.1), 0.98)
    for k in range(4):
        cv.line(x - h * 0.03 + k * h * 0.02, y - h * 0.95, x - h * 0.03 + k * h * 0.02, y - h * 0.18, (0.9, 0.88, 0.8), h * 0.007, opacity=0.7)


def draw_tent(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.85, 0.55, 0.2))
    light, dark = light_gradient(base, pal, 0.3)
    soft_shadow(cv, x, y + h * 0.01, h * 0.65, h * 0.06, 0.4, pal.shadow)
    cv.polygon([(x, y - h), (x + h * 0.62, y), (x - h * 0.62, y)], base, 0.98, feather=0.9)
    cv.polygon([(x, y - h), (x + h * 0.62, y), (x + h * 0.1, y)], mix(base, dark, 0.35), 0.95, feather=0.9)
    cv.polygon([(x, y - h * 0.72), (x + h * 0.22, y), (x - h * 0.22, y)], (0.12, 0.1, 0.1), 0.95, feather=0.8)
    cv.line(x, y - h, x, y - h * 1.1, (0.3, 0.25, 0.2), h * 0.02)
    cv.polygon([(x, y - h * 1.1), (x + h * 0.12, y - h * 1.05), (x, y - h * 1.0)], pal.accent, 0.95)


def draw_campfire(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    soft_shadow(cv, x, y + h * 0.01, h * 0.4, h * 0.05, 0.35, pal.shadow)
    # logs
    for k in (-1, 1):
        cv.line(x - k * h * 0.28, y - h * 0.02, x + k * h * 0.12, y - h * 0.2, (0.35, 0.22, 0.12), h * 0.07)
    # flames
    for k, col, sc in ((0, (1.0, 0.45, 0.1), 1.0), (1, (1.0, 0.75, 0.25), 0.72), (2, (1.0, 0.95, 0.75), 0.45)):
        fl = [(x, y - h * (0.2 + 0.55 * sc)), (x + h * 0.16 * sc, y - h * 0.36), (x + h * 0.12 * sc, y - h * 0.18),
              (x, y - h * 0.1), (x - h * 0.12 * sc, y - h * 0.18), (x - h * 0.16 * sc, y - h * 0.36)]
        cv.polygon(fl, col, 0.9, mode="screen", feather=2.0)
    glow(cv, x, y - h * 0.4, h * 1.1, (1.0, 0.6, 0.2), 0.55, "screen")
    # sparks
    for _ in range(8):
        cv.circle(x + rng.uniform(-0.25, 0.25) * h, y - h * rng.uniform(0.5, 1.0), h * 0.012, (1.0, 0.8, 0.4), 0.8, mode="screen")


def draw_crystal(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.4, 0.85, 0.95))
    light, dark = light_gradient(base, pal, 0.35)
    soft_shadow(cv, x, y + h * 0.01, h * 0.35, h * 0.05, 0.35, pal.shadow)
    glow(cv, x, y - h * 0.5, h * 0.85, base, 0.45, "screen")
    # main crystal + side shards
    def shard(cx, w, hh, tilt):
        top = (cx + tilt * w * 0.5, y - hh)
        pts = [(cx - w * 0.5, y), (cx - w * 0.5, y - hh * 0.72), top, (cx + w * 0.5, y - hh * 0.72), (cx + w * 0.5, y)]
        cv.polygon(pts, mix(base, light, 0.2), 0.95, feather=0.7)
        cv.polygon([(cx, y), (cx - w * 0.5, y - hh * 0.72), top, (cx, y - hh * 0.8)], light, 0.55, feather=0.7)
        cv.polygon([(cx, y), (cx + w * 0.5, y - hh * 0.72), top, (cx, y - hh * 0.8)], dark, 0.45, feather=0.7)
    shard(x - h * 0.2, h * 0.22, h * 0.5, -0.3)
    shard(x + h * 0.22, h * 0.2, h * 0.44, 0.3)
    shard(x, h * 0.3, h * 0.92, 0.0)
    for _ in range(5):
        cv.circle(x + rng.uniform(-0.35, 0.35) * h, y - h * rng.uniform(0.3, 0.95), h * 0.015, (1, 1, 1), 0.8, mode="screen")


def draw_crystalball(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.55, 0.35, 0.85))
    soft_shadow(cv, x, y + h * 0.01, h * 0.32, h * 0.04, 0.35, pal.shadow)
    cv.ellipse(x, y - h * 0.05, h * 0.24 * cv.h / cv.w, h * 0.07, (0.35, 0.25, 0.15), 0.98)
    cy = y - h * 0.55
    r = h * 0.36
    glow(cv, x, cy, h * 0.85, base, 0.5, "screen")
    cv.circle(x, cy, r, mix(base, pal.shadow, 0.35), 0.92)
    n = fbm_stub = None
    # inner swirl
    for k in range(3):
        ang = rng.uniform(0, 2 * np.pi)
        cv.ellipse(x + np.cos(ang) * r * 0.2, cy + np.sin(ang) * r * 0.2, r * rng.uniform(0.3, 0.5), r * rng.uniform(0.15, 0.3),
                   mix(base, (1, 1, 1), 0.4), 0.4, angle=rng.uniform(0, 180), mode="screen", feather=3.0)
    cv.ellipse(x - r * 0.35 * cv.h / cv.w, cy - r * 0.35, r * 0.22 * cv.h / cv.w, r * 0.16, (1, 1, 1), 0.65, mode="screen", feather=1.5)
    cv.ellipse_stroke(x, cy, r * cv.h / cv.w, r, mix(base, (1, 1, 1), 0.3), h * 0.02, opacity=0.6)


def draw_portal(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.55, 0.25, 0.9))
    cy = y - h * 0.55
    rx = h * 0.32 * cv.h / cv.w
    ry = h * 0.48
    glow(cv, x, cy, h * 1.0, base, 0.5, "screen")
    # outer ring
    cv.ellipse(x, cy, rx * 1.12, ry * 1.08, mix(base, pal.shadow, 0.5), 0.98, feather=1.0)
    # swirling interior
    for k in range(6):
        t = k / 6
        cv.ellipse(x, cy, rx * (1 - t * 0.8), ry * (1 - t * 0.8), mix(base, pal.accent2 if k % 2 else (1, 1, 1), 0.25 + t * 0.4),
                   0.45, angle=k * 40, mode="screen", feather=2.5)
    cv.ellipse(x, cy, rx * 0.25, ry * 0.25, (1, 1, 1), 0.7, mode="screen", feather=4.0)
    # runes/particles
    for _ in range(12):
        ang = rng.uniform(0, 2 * np.pi)
        rad = rng.uniform(1.0, 1.35)
        cv.circle(x + np.cos(ang) * rx * rad, cy + np.sin(ang) * ry * rad, h * 0.015, pal.accent2, 0.8, mode="screen")


def draw_planet(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.25, 0.5, 0.85))
    subtype = (obj.extra.get("subtype") or "").lower()
    cy = y - h * 0.5
    r = h * 0.38
    if "moon" in subtype:
        base = (0.86, 0.86, 0.82)
        glow(cv, x, cy, r * 3.2, pal.sun_glow, 0.35, "screen")
        cv.circle(x, cy, r, base, 0.98, feather=1.0)
        for _ in range(8):
            ang = rng.uniform(0, 2 * np.pi)
            d = rng.uniform(0, r * 0.7)
            cv.circle(x + np.cos(ang) * d * cv.h / cv.w, cy + np.sin(ang) * d, r * rng.uniform(0.08, 0.22), mix(base, pal.shadow, 0.35), 0.35, feather=1.0)
        # crescent shadow
        if rng.random() < 0.5:
            cv.circle(x + r * 0.45 * cv.h / cv.w, cy - r * 0.1, r * 0.9, pal.sky_top, 0.95, feather=2.0)
        return
    light, dark = light_gradient(base, pal, 0.35)
    glow(cv, x, cy, r * 2.5, base, 0.3, "screen")
    # ring behind
    has_ring = "ring" in subtype or "saturn" in subtype or rng.random() < 0.35
    if has_ring:
        cv.ellipse_stroke(x, cy, r * 1.85 * cv.h / cv.w, r * 0.42, mix(base, (1, 1, 0.9), 0.5), h * 0.05, angle=-18, opacity=0.85)
    # sphere with shading
    m = poly_mask(cv, smooth_closed_blob(x, cy, r * cv.h / cv.w, r, n=28), feather=1.0)
    from zero_image.rendering.color import gradient_ramp
    ramp = gradient_ramp([light, base, dark, mix(dark, pal.shadow, 0.5)], cv.h)[:, None, :]
    arr = np.broadcast_to(ramp, (cv.h, cv.w, 3)).astype(np.float32).copy()
    # horizontal bands
    for k in range(4):
        yy = cy - r + r * 2 * rng.uniform(0.15, 0.85)
        cv.ellipse(x, yy, r * cv.h / cv.w, r * 0.08, mix(base, (1, 1, 1), 0.2), 0.25, feather=2.0)
    cv.paint_mask(m, arr, 0.98)
    # terminator shadow
    sh = radial_mask(cv, x + r * 0.8 * cv.h / cv.w, cy + r * 0.3, r * 1.6, r * 1.4, power=1.3)
    cv.paint_mask(sh.astype(np.float32), pal.shadow, 0.6, "normal")
    cv.ellipse(x - r * 0.4 * cv.h / cv.w, cy - r * 0.4, r * 0.25 * cv.h / cv.w, r * 0.15, (1, 1, 1), 0.4, mode="screen", feather=2.0)
    if has_ring:
        # front half of ring
        pts = []
        for k in range(13):
            a = k * np.pi / 12
            pts.append((x + np.cos(a) * r * 1.85 * cv.h / cv.w, cy + np.sin(a) * r * 0.42 - np.cos(a) * r * 0.1))
        cv.polyline(pts, mix(base, (1, 1, 0.9), 0.5), h * 0.045, opacity=0.85)


def draw_chair(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.5, 0.32, 0.18))
    light, dark = light_gradient(base, pal, 0.3)
    subtype = (obj.extra.get("subtype") or "").lower()
    soft_shadow(cv, x, y + h * 0.01, h * 0.42, h * 0.05, 0.4, pal.shadow)
    if any(k in subtype for k in ("sofa", "couch")):
        cv.rounded_rect(x - h * 0.7, y - h * 0.55, x + h * 0.7, y, h * 0.12, base, 0.98)
        cv.rounded_rect(x - h * 0.7, y - h * 0.95, x + h * 0.7, y - h * 0.5, h * 0.12, mix(base, light, 0.15), 0.98)
        for k in (-0.35, 0.35):
            cv.rounded_rect(x + k * h - h * 0.28, y - h * 0.75, x + k * h + h * 0.28, y - h * 0.5, h * 0.08, mix(base, dark, 0.15), 0.95)
        return
    if "throne" in subtype:
        base = (0.75, 0.2, 0.2)
        cv.rounded_rect(x - h * 0.32, y - h * 0.55, x + h * 0.32, y, h * 0.05, base, 0.98)
        cv.polygon([(x - h * 0.36, y - h * 0.5), (x - h * 0.36, y - h * 0.95), (x, y - h * 1.08), (x + h * 0.36, y - h * 0.95), (x + h * 0.36, y - h * 0.5)], base, 0.98, feather=0.8)
        for k in (-1, 1):
            cv.rounded_rect(x + k * h * 0.4 - h * 0.06, y - h * 0.7, x + k * h * 0.4 + h * 0.06, y, h * 0.03, (0.85, 0.68, 0.25), 0.98)
        cv.ellipse(x, y - h * 0.82, h * 0.16 * cv.h / cv.w, h * 0.16, (0.85, 0.68, 0.25), 0.8)
        return
    # chair: seat, back, legs
    cv.rounded_rect(x - h * 0.32, y - h * 0.46, x + h * 0.32, y - h * 0.36, h * 0.03, base, 0.98)
    cv.rounded_rect(x - h * 0.32, y - h, x + h * 0.32, y - h * 0.5, h * 0.04, mix(base, light, 0.1), 0.98)
    for k in (-0.26, 0.26):
        cv.rect(x + k * h - h * 0.03, y - h * 0.38, x + k * h + h * 0.03, y, mix(base, dark, 0.25), 0.98)


def draw_table(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.5, 0.33, 0.2))
    light, dark = light_gradient(base, pal, 0.3)
    soft_shadow(cv, x, y + h * 0.01, h * 0.7, h * 0.06, 0.4, pal.shadow)
    # top
    cv.polygon([(x - h * 0.8, y - h * 0.62), (x - h * 0.72, y - h * 0.72), (x + h * 0.72, y - h * 0.72), (x + h * 0.8, y - h * 0.62)], mix(base, light, 0.2), 0.98, feather=0.7)
    cv.rect(x - h * 0.78, y - h * 0.62, x + h * 0.78, y - h * 0.54, base, 0.98)
    for k in (-0.62, 0.62):
        cv.rect(x + k * h - h * 0.045, y - h * 0.54, x + k * h + h * 0.045, y, mix(base, dark, 0.2), 0.98)


def draw_food(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    kind = obj.kind
    base = _base(obj, {"cake": (0.95, 0.65, 0.75), "pizza": (0.95, 0.7, 0.25), "burger": (0.75, 0.45, 0.2), "fruit": (0.85, 0.2, 0.2),
                       "sushi": (0.95, 0.95, 0.93), "bread": (0.8, 0.58, 0.3)}.get(kind, (0.85, 0.6, 0.3)))
    subtype = (obj.extra.get("subtype") or "").lower()
    light, dark = light_gradient(base, pal, 0.3)
    soft_shadow(cv, x, y + h * 0.01, h * 0.45, h * 0.05, 0.4, pal.shadow)
    if kind == "cake":
        # layered cake with frosting and cherry
        for i in range(3):
            w = h * (0.62 - i * 0.14)
            yb = y - h * (0.0 + i * 0.24)
            cv.rounded_rect(x - w / 2, yb - h * 0.24, x + w / 2, yb, h * 0.04, mix(base, (0.95, 0.75, 0.55), 0.45 if i % 2 else 0.2), 0.98)
            cv.rounded_rect(x - w / 2, yb - h * 0.24, x + w / 2, yb - h * 0.17, h * 0.03, mix(base, (1, 1, 1), 0.4), 0.95)
        cv.circle(x, y - h * 0.8, h * 0.07, (0.85, 0.15, 0.2), 0.98)
        cv.line(x, y - h * 0.85, x + h * 0.03, y - h * 0.94, (0.3, 0.5, 0.2), h * 0.015)
        if "cupcake" in subtype:
            cv.polygon([(x - h * 0.24, y), (x - h * 0.3, y - h * 0.34), (x + h * 0.3, y - h * 0.34), (x + h * 0.24, y)], mix(base, (0.9, 0.7, 0.4), 0.4), 0.98)
            cv.ellipse(x, y - h * 0.46, h * 0.32 * cv.h / cv.w, h * 0.2, mix(base, (1, 1, 1), 0.35), 0.98)
            cv.circle(x, y - h * 0.68, h * 0.07, (0.85, 0.15, 0.2), 0.98)
        return
    if kind == "pizza":
        cv.ellipse(x, y - h * 0.2, h * 0.55 * cv.h / cv.w, h * 0.22, (0.82, 0.6, 0.3), 0.98)
        cv.ellipse(x, y - h * 0.24, h * 0.46 * cv.h / cv.w, h * 0.17, (0.95, 0.72, 0.25), 0.98)
        for _ in range(7):
            ang = rng.uniform(0, 2 * np.pi)
            rr = rng.uniform(0, 0.35)
            cv.circle(x + np.cos(ang) * rr * h * cv.h / cv.w, y - h * 0.24 + np.sin(ang) * rr * h * 0.5, h * 0.04, (0.75, 0.15, 0.12), 0.9)
        for _ in range(3):
            cv.ellipse(x + rng.uniform(-0.3, 0.3) * h * cv.h / cv.w, y - h * 0.24 + rng.uniform(-0.08, 0.08) * h, h * 0.04, h * 0.025, (0.3, 0.55, 0.25), 0.85)
        return
    if kind == "burger":
        cv.ellipse(x, y - h * 0.12, h * 0.42 * cv.h / cv.w, h * 0.14, (0.8, 0.55, 0.28), 0.98)
        cv.rounded_rect(x - h * 0.44, y - h * 0.34, x + h * 0.44, y - h * 0.22, h * 0.04, (0.45, 0.25, 0.12), 0.98)
        cv.polyline([(x - h * 0.44, y - h * 0.34), (x - h * 0.3, y - h * 0.42), (x + h * 0.3, y - h * 0.4), (x + h * 0.44, y - h * 0.34)], (0.35, 0.65, 0.25), h * 0.05, opacity=0.9)
        cv.polygon([(x - h * 0.44, y - h * 0.36), (x - h * 0.3, y - h * 0.45), (x - h * 0.1, y - h * 0.38), (x + h * 0.1, y - h * 0.46), (x + h * 0.3, y - h * 0.38), (x + h * 0.44, y - h * 0.36)], (0.98, 0.78, 0.25), 0.95)
        cv.ellipse(x, y - h * 0.62, h * 0.44 * cv.h / cv.w, h * 0.2, (0.85, 0.6, 0.3), 0.98)
        for _ in range(6):
            cv.ellipse(x + rng.uniform(-0.3, 0.3) * h * cv.h / cv.w, y - h * 0.66 + rng.uniform(-0.05, 0.05) * h, h * 0.02, h * 0.015, (0.95, 0.85, 0.65), 0.8)
        return
    if kind == "fruit":
        if "banana" in subtype:
            pts = [(x - h * 0.36, y - h * 0.7), (x - h * 0.1, y - h * 0.25), (x + h * 0.34, y - h * 0.14), (x + h * 0.38, y - h * 0.28), (x + h * 0.05, y - h * 0.45), (x - h * 0.25, y - h * 0.82)]
            cv.polygon(pts, (0.98, 0.86, 0.25), 0.98, feather=0.9)
            cv.polygon([(x - h * 0.3, y - h * 0.72), (x - h * 0.05, y - h * 0.36), (x + h * 0.3, y - h * 0.22), (x + h * 0.1, y - h * 0.34), (x - h * 0.2, y - h * 0.7)], (0.9, 0.72, 0.15), 0.6)
            return
        if "grape" in subtype:
            for i in range(9):
                cv.circle(x + rng.uniform(-0.2, 0.2) * h * cv.h / cv.w, y - h * (0.15 + (i // 3) * 0.16) + rng.uniform(-0.03, 0.03), h * 0.1, mix(base, (0.4, 0.2, 0.5), 0.5), 0.97)
            return
        if "cherry" in subtype:
            for k in (-0.2, 0.2):
                cv.circle(x + k * h * cv.h / cv.w, y - h * 0.25, h * 0.16, (0.8, 0.12, 0.18), 0.98)
                cv.line(x + k * h * cv.h / cv.w, y - h * 0.38, x, y - h * 0.7, (0.3, 0.5, 0.2), h * 0.02)
            return
        # apple-like round fruit
        cv.ellipse(x, y - h * 0.42, h * 0.38 * cv.h / cv.w, h * 0.4, base, 0.98, feather=1.0)
        cv.ellipse(x - h * 0.14 * cv.h / cv.w, y - h * 0.56, h * 0.12 * cv.h / cv.w, h * 0.16, (1, 1, 1), 0.35, mode="screen", feather=2.0)
        cv.line(x, y - h * 0.8, x + h * 0.04, y - h * 0.95, (0.35, 0.25, 0.12), h * 0.03)
        cv.ellipse(x + h * 0.1 * cv.h / cv.w, y - h * 0.9, h * 0.12 * cv.h / cv.w, h * 0.06, (0.3, 0.55, 0.25), 0.95, angle=-30)
        return
    if kind == "sushi":
        # ramen bowl or sushi plate
        if "ramen" in subtype or "noodle" in subtype:
            cv.ellipse(x, y - h * 0.3, h * 0.55 * cv.h / cv.w, h * 0.32, (0.2, 0.2, 0.24), 0.98)
            cv.ellipse(x, y - h * 0.42, h * 0.48 * cv.h / cv.w, h * 0.2, (0.85, 0.55, 0.25), 0.98)
            cv.ellipse(x, y - h * 0.46, h * 0.34 * cv.h / cv.w, h * 0.12, (0.92, 0.75, 0.45), 0.9)
            cv.circle(x - h * 0.12 * cv.h / cv.w, y - h * 0.48, h * 0.07, (0.98, 0.95, 0.9), 0.95)
            cv.circle(x - h * 0.12 * cv.h / cv.w, y - h * 0.48, h * 0.035, (0.98, 0.78, 0.2), 0.95)
            cv.ellipse(x + h * 0.15 * cv.h / cv.w, y - h * 0.48, h * 0.09 * cv.h / cv.w, h * 0.05, (0.3, 0.5, 0.25), 0.9)
            for k in range(3):
                sx = x + (k - 1) * h * 0.14
                cv.polyline([(sx, y - h * 0.6), (sx + h * 0.03, y - h * 0.75), (sx - h * 0.02, y - h * 0.9)], (1, 1, 1), h * 0.025, opacity=0.35, mode="screen")
            return
        # sushi pieces
        for k in range(3):
            sx = x + (k - 1) * h * 0.32
            cv.rounded_rect(sx - h * 0.14, y - h * 0.3, sx + h * 0.14, y - h * 0.04, h * 0.05, (0.96, 0.95, 0.92), 0.98)
            cv.ellipse(sx, y - h * 0.34, h * 0.15 * cv.h / cv.w, h * 0.08, mix(base, (0.95, 0.45, 0.3), 0.6), 0.97)
        return
    # bread / generic baked
    cv.ellipse(x, y - h * 0.36, h * 0.5 * cv.h / cv.w, h * 0.32, base, 0.98, feather=1.0)
    for k in range(3):
        cv.line(x - h * 0.2 + k * h * 0.2, y - h * 0.58, x - h * 0.1 + k * h * 0.2, y - h * 0.32, mix(base, (0.5, 0.3, 0.1), 0.5), h * 0.03, opacity=0.6)
    cv.ellipse(x - h * 0.15 * cv.h / cv.w, y - h * 0.5, h * 0.18 * cv.h / cv.w, h * 0.08, (1, 0.95, 0.8), 0.35, mode="screen", feather=2.0)


def draw_map(ctx, obj, x, y, h, rng):
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, (0.85, 0.75, 0.55))
    soft_shadow(cv, x, y + h * 0.01, h * 0.4, h * 0.04, 0.35, pal.shadow)
    pts = [(x - h * 0.45, y - h * 0.1), (x - h * 0.42, y - h * 0.72), (x + h * 0.4, y - h * 0.82), (x + h * 0.45, y - h * 0.18)]
    cv.polygon(pts, base, 0.98, feather=0.8)
    cv.polyline([(x - h * 0.2, y - h * 0.2), (x - h * 0.05, y - h * 0.5), (x + h * 0.12, y - h * 0.45), (x + h * 0.22, y - h * 0.68)], (0.55, 0.35, 0.2), h * 0.02, opacity=0.7)
    cv.polyline([(x - h * 0.15, y - h * 0.3), (x + h * 0.05, y - h * 0.6), (x + h * 0.25, y - h * 0.55)], (0.55, 0.35, 0.2), h * 0.015, opacity=0.6)
    cv.line(x + h * 0.15, y - h * 0.35, x + h * 0.15, y - h * 0.5, (0.8, 0.15, 0.15), h * 0.02)
    cv.line(x + h * 0.1, y - h * 0.42, x + h * 0.2, y - h * 0.42, (0.8, 0.15, 0.15), h * 0.02)


def draw_prop(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    kind = obj.kind
    fn = {
        "bottle": draw_bottle, "mug": draw_mug, "vase": draw_vase, "book": draw_book, "lamp": draw_lamp,
        "candle": draw_candle, "clock": draw_clock, "camera": draw_camera, "phone": draw_phone,
        "laptop": draw_laptop, "headphones": draw_headphones, "sneaker": draw_sneaker, "hat": draw_hat,
        "sword": draw_sword, "chest": draw_chest, "key": draw_key, "umbrella": draw_umbrella,
        "guitar": draw_guitar, "tent": draw_tent, "campfire": draw_campfire, "crystal": draw_crystal,
        "crystalball": draw_crystalball, "portal": draw_portal, "planet": draw_planet,
        "chair": draw_chair, "table": draw_table, "map": draw_map,
    }.get(kind)
    if fn is not None:
        fn(ctx, obj, x, y, h, rng)
    elif kind in ("cake", "pizza", "burger", "fruit", "sushi", "bread"):
        draw_food(ctx, obj, x, y, h, rng)
    else:
        draw_generic(ctx, obj, x, y, h, rng)


def draw_generic(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    """Unknown object kind → an artistic abstract sculpture built from the prompt colour."""
    cv, pal = ctx.canvas, ctx.palette
    base = _base(obj, pal.accent)
    light, dark = light_gradient(base, pal, 0.3)
    soft_shadow(cv, x, y + h * 0.01, h * 0.35, h * 0.05, 0.4, pal.shadow)
    # stacked organic forms
    for i in range(3):
        r = h * (0.32 - i * 0.07)
        cy = y - h * (0.22 + i * 0.26)
        pts = smooth_closed_blob(x + rng.uniform(-0.04, 0.04) * h, cy, r * cv.h / cv.w, r * 0.9, n=14, wobble=0.12, rng=rng)
        m = poly_mask(cv, pts, feather=1.0)
        mask_gradient_h(cv, m, mix(base, light, 0.2 + i * 0.1), mix(base, dark, 0.2), 0.97)
    cv.ellipse(x - h * 0.1 * cv.h / cv.w, y - h * 0.72, h * 0.1 * cv.h / cv.w, h * 0.16, (1, 1, 1), 0.4, mode="screen", feather=2.0)
