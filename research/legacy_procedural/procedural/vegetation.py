"""Vegetation and nature generators: trees, pines, palms, cacti, flowers, mushrooms, bushes, rocks."""

from __future__ import annotations

import numpy as np

from zero_image.procedural.util import (
    RenderContext,
    bezier,
    clamp,
    ellipse_mask,
    glow,
    light_gradient,
    mask_gradient,
    poly_mask,
    radial_mask,
    soft_shadow,
    smooth_closed_blob,
)
from zero_image.rendering.color import RGB, adjust_hsv, mix, shade
from zero_image.rendering.canvas import Canvas


def _foliage_colors(ctx: RenderContext, base: RGB) -> tuple[RGB, RGB, RGB]:
    """Return (light, mid, dark) foliage colours adapted to palette/time of day."""
    pal = ctx.palette
    mid = saturate(mix(base, pal.ambient, 0.22), 0.95 + 0.1 * pal.saturation)
    light = mix(mid, mix(pal.light, (1.0, 0.95, 0.75), 0.35), 0.42)
    dark = mix(shade(mid, 0.5), pal.shadow, 0.45)
    return light, mid, dark


def _trunk_color(ctx: RenderContext, base: RGB | None = None) -> RGB:
    bark = base or (0.34, 0.24, 0.16)
    return mix(bark, ctx.palette.shadow, 0.25)


# ----------------------------------------------------------------------- trees
def draw_tree(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator,
              silhouette: bool = False) -> None:
    cv = ctx.canvas
    pal = ctx.palette
    subtype = (obj.extra.get("subtype") or "").lower() if obj is not None else ""
    foliage_base: RGB = obj.color if (obj is not None and obj.color is not None) else (0.20, 0.45, 0.20)
    if subtype in ("sakura", "cherry blossom", "cherry blossom tree"):
        foliage_base = (0.98, 0.70, 0.80)
    if any(k in subtype for k in ("willow",)):
        foliage_base = (0.42, 0.58, 0.25)
    if any(k in (subtype + " " + " ".join(obj.attributes if obj else [])) for k in ("autumn", "fall", "maple")):
        foliage_base = rng.choice(np.array([(0.85, 0.35, 0.12), (0.9, 0.55, 0.15), (0.75, 0.2, 0.1)], dtype=np.float32))
    light, mid, dark = _foliage_colors(ctx, foliage_base)
    if silhouette:
        light = mid = dark = mix(pal.mountain_near, pal.shadow, 0.5)
    trunk = _trunk_color(ctx, (0.88, 0.85, 0.80) if "birch" in subtype else None)
    if silhouette:
        trunk = dark

    # contact shadow
    if not silhouette:
        soft_shadow(cv, x, y + h * 0.01, h * 0.38, h * 0.07, 0.35 * (1 - pal.darkness * 0.5), pal.shadow)

    trunk_w = h * 0.075
    trunk_top = y - h * 0.52
    # trunk polygon with slight taper and lean
    lean = rng.uniform(-0.03, 0.03) * h
    pts = [
        (x - trunk_w * 0.65, y), (x - trunk_w * 0.35, trunk_top), (x + lean + trunk_w * 0.35, trunk_top),
        (x + trunk_w * 0.65, y),
    ]
    tm = poly_mask(cv, pts, feather=0.7)
    tlight, tdark = light_gradient(trunk, pal, 0.22)
    # shade from light side
    lx = ctx.light_pos[0]
    mask_gradient(cv, tm, tlight if lx > x else tdark, tdark if lx > x else tlight, 0.98)

    # branches
    crown_y = y - h * 0.70
    crown_rx = h * 0.40
    crown_ry = h * 0.32
    for i in range(3):
        bx = x + lean + rng.uniform(-0.4, 0.4) * crown_rx
        by = trunk_top - rng.uniform(0.0, 0.15) * h
        cv.polyline([(x + lean, trunk_top + h * 0.02), ((x + lean + bx) / 2, (trunk_top + by) / 2 - h * 0.03), (bx, by)],
                    tdark, max(0.004, h * 0.022), opacity=0.95)

    # foliage: layered blobs (dark back → light front toward the light)
    n_blobs = int(clamp(16 * ctx.detail, 9, 26))
    blobs = []
    for i in range(n_blobs):
        ang = rng.uniform(0, 2 * np.pi)
        rad = rng.uniform(0.0, 1.0) ** 0.6
        bx = x + lean + np.cos(ang) * rad * crown_rx * 0.85
        by = crown_y + np.sin(ang) * rad * crown_ry * 0.85
        br = rng.uniform(0.30, 0.55) * crown_rx
        blobs.append((bx, by, br))
    lx = ctx.light_pos[0]
    ly = ctx.light_pos[1]
    for bx, by, br in blobs:
        # brightness by proximity to light direction
        dir_lit = 0.5 + 0.5 * ((bx - x) / max(crown_rx, 1e-3) * (1 if lx > x else -1) + (crown_y - by) / max(crown_ry, 1e-3) * 0.4)
        dir_lit = clamp(dir_lit + rng.uniform(-0.15, 0.15))
        col = mix(dark, mid, clamp(dir_lit * 1.4)) if dir_lit < 0.6 else mix(mid, light, (dir_lit - 0.6) / 0.4)
        cv.ellipse(bx, by, br * cv.h / cv.w * 1.05, br, col, opacity=0.92 if ctx.style != "watercolor" else 0.75,
                   feather=1.2 if ctx.style != "anime" else 0.8)
    # highlight dabs on the lit side
    if not silhouette and ctx.style != "watercolor":
        for _ in range(int(8 * ctx.detail)):
            ang = rng.uniform(-np.pi, 0.0) if ly < crown_y else rng.uniform(0, np.pi)
            rad = rng.uniform(0.1, 0.7)
            bx = x + lean + np.cos(ang) * rad * crown_rx * (0.9 if lx > x else -0.9) * (1 if lx > x else -1)
            by = crown_y + np.sin(ang) * rad * crown_ry
            cv.ellipse(bx, by, crown_rx * 0.18 * cv.h / cv.w, crown_ry * 0.16, light, opacity=0.35, feather=1.0)

    # willow: drooping strands
    if "willow" in subtype:
        for _ in range(int(14 * ctx.detail)):
            sx = x + lean + rng.uniform(-1, 1) * crown_rx
            sy = crown_y - crown_ry * rng.uniform(-0.2, 0.4)
            ln = rng.uniform(0.5, 1.1) * crown_ry
            cv.polyline([(sx, sy), (sx + rng.uniform(-0.02, 0.02), sy + ln * 0.5), (sx + rng.uniform(-0.03, 0.03), sy + ln)],
                        mix(mid, light, rng.uniform(0.2, 0.6)), max(0.002, h * 0.012), opacity=0.6)

    # tree base grass tufts
    if not silhouette and ctx.style != "minimalist":
        for _ in range(4):
            gx = x + rng.uniform(-0.6, 0.6) * trunk_w * 2
            cv.line(gx, y, gx + rng.uniform(-0.01, 0.01), y - h * 0.04, dark, 0.003, opacity=0.7)


def draw_pine(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator,
              silhouette: bool = False) -> None:
    cv = ctx.canvas
    pal = ctx.palette
    base: RGB = obj.color if (obj is not None and obj.color is not None) else (0.10, 0.30, 0.16)
    light, mid, dark = _foliage_colors(ctx, base)
    if silhouette:
        light = mid = dark = mix(pal.mountain_near, pal.shadow, 0.5)
    if not silhouette:
        soft_shadow(cv, x, y + h * 0.01, h * 0.26, h * 0.05, 0.35, pal.shadow)
    trunk = _trunk_color(ctx) if not silhouette else dark
    cv.rect(x - h * 0.025, y - h * 0.18, x + h * 0.025, y, trunk, 0.98)
    tiers = 5
    snow = ctx.spec.weather == "snow" or ctx.spec.environment == "snow"
    lx = ctx.light_pos[0]
    for i in range(tiers):
        t = i / (tiers - 1)  # 0 bottom .. 1 top
        yb = y - h * (0.12 + 0.62 * t)
        yt = y - h * (0.36 + 0.64 * t)
        halfw = h * 0.26 * (1 - t * 0.82)
        pts = [(x, yt)]
        # jagged right side
        steps = 4
        for s in range(1, steps + 1):
            f = s / steps
            pts.append((x + halfw * f, yt + (yb - yt) * f))
            if s < steps:
                pts.append((x + halfw * f * 0.82, yt + (yb - yt) * (f + 0.02)))
        for s in range(steps, 0, -1):
            f = s / steps
            pts.append((x - halfw * f, yt + (yb - yt) * f))
            if s < steps:
                pts.append((x - halfw * f * 0.82, yt + (yb - yt) * (f + 0.02)))
        m = poly_mask(cv, pts, feather=0.8)
        col = mix(dark, mid, 0.4 + 0.5 * t)
        c_left = mix(col, light, 0.25) if lx < x else mix(col, dark, 0.3)
        c_right = mix(col, light, 0.25) if lx > x else mix(col, dark, 0.3)
        from zero_image.procedural.util import mask_gradient_h

        mask_gradient_h(cv, m, c_left, c_right, 0.97)
        if snow:
            snow_pts = [(x, yt), (x + halfw * 0.55, yt + (yb - yt) * 0.42), (x, yt + (yb - yt) * 0.28), (x - halfw * 0.55, yt + (yb - yt) * 0.42)]
            cv.polygon(snow_pts, (0.94, 0.96, 1.0), 0.85, feather=1.0)


def draw_palm(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv = ctx.canvas
    pal = ctx.palette
    base: RGB = obj.color if (obj is not None and obj.color is not None) else (0.25, 0.55, 0.25)
    light, mid, dark = _foliage_colors(ctx, base)
    soft_shadow(cv, x, y + h * 0.01, h * 0.3, h * 0.05, 0.32, pal.shadow)
    # curved trunk
    lean = rng.uniform(0.1, 0.22) * h * rng.choice([-1, 1])
    top = (x + lean, y - h * 0.78)
    p0 = (x, y)
    p1 = (x + lean * 0.15, y - h * 0.35)
    p2 = (x + lean * 0.6, y - h * 0.62)
    p3 = top
    curve = bezier(p0, p1, p2, p3, 14)
    trunk = _trunk_color(ctx, (0.55, 0.42, 0.28))
    for i in range(len(curve) - 1):
        w = h * 0.055 * (1 - i / len(curve) * 0.45)
        cv.line(curve[i][0], curve[i][1], curve[i + 1][0], curve[i + 1][1], mix(trunk, pal.light, 0.12), w, opacity=0.98)
    # fronds
    n = 8
    for i in range(n):
        ang = -np.pi * 0.95 + i * (np.pi * 1.9 / (n - 1)) + rng.uniform(-0.1, 0.1)
        length = h * rng.uniform(0.34, 0.48)
        droop = rng.uniform(0.25, 0.5)
        tip = (top[0] + np.cos(ang) * length, top[1] + np.sin(ang) * length * 0.55 + droop * length * 0.55)
        midp = (top[0] + np.cos(ang) * length * 0.55, top[1] + np.sin(ang) * length * 0.3 - length * 0.08)
        col = mix(mid, light, rng.uniform(0.1, 0.55))
        pts = bezier(top, midp, ((midp[0] + tip[0]) / 2, midp[1] - length * 0.05), tip, 12)
        # leaf blade: polyline thick at base tapering — approximate with two strokes
        cv.polyline(pts, mix(col, dark, 0.35), h * 0.028, opacity=0.9)
        cv.polyline([(p[0], p[1] - h * 0.01) for p in pts], col, h * 0.014, opacity=0.85)
        # leaflets
        for k in range(3, len(pts), 2):
            px, py = pts[k]
            cv.line(px, py, px + rng.uniform(-0.02, 0.02), py + h * 0.05, col, h * 0.009, opacity=0.7)
    # coconuts
    for _ in range(2):
        cv.circle(top[0] + rng.uniform(-0.02, 0.02), top[1] + h * 0.03, h * 0.022, (0.32, 0.22, 0.12), 0.95)


def draw_cactus(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv = ctx.canvas
    pal = ctx.palette
    base: RGB = obj.color if (obj is not None and obj.color is not None) else (0.22, 0.52, 0.28)
    light, mid, dark = _foliage_colors(ctx, base)
    soft_shadow(cv, x, y + h * 0.01, h * 0.26, h * 0.04, 0.3, pal.shadow)
    w = h * 0.16
    # main column
    m = poly_mask(cv, [(x - w / 2, y), (x - w / 2, y - h * 0.8), (x - w * 0.25, y - h * 0.9), (x + w * 0.25, y - h * 0.9),
                       (x + w / 2, y - h * 0.8), (x + w / 2, y)], feather=1.0)
    from zero_image.procedural.util import mask_gradient_h

    lx = ctx.light_pos[0]
    mask_gradient_h(cv, m, light if lx < x else dark, dark if lx < x else light, 0.98)
    # arms
    for side in (-1, 1):
        if rng.random() < 0.85:
            ay = y - h * rng.uniform(0.32, 0.55)
            al = h * rng.uniform(0.22, 0.34)
            ax = x + side * w * 0.5
            cv.polyline([(ax, ay), (ax + side * al * 0.45, ay), (ax + side * al * 0.45, ay - al * 0.55)], mid, w * 0.55, opacity=0.98)
            cv.polyline([(ax + side * al * 0.45, ay - al * 0.55), (ax + side * al * 0.45, ay - al * 0.62)], light, w * 0.5, opacity=0.8)
    # ribs + spines
    for i in range(5):
        yy = y - h * (0.1 + i * 0.16)
        cv.line(x - w * 0.42, yy, x + w * 0.42, yy, mix(dark, mid, 0.5), h * 0.006, opacity=0.4)
    for _ in range(int(16 * ctx.detail)):
        sx = x + rng.uniform(-0.5, 0.5) * w
        sy = y - rng.uniform(0.05, 0.85) * h
        cv.line(sx, sy, sx + rng.uniform(-1, 1) * w * 0.15, sy + rng.uniform(-1, 1) * w * 0.15, (0.95, 0.92, 0.75), h * 0.004, opacity=0.6)
    if rng.random() < 0.6:
        cv.circle(x, y - h * 0.93, h * 0.035, (1.0, 0.45, 0.55), 0.95)


def draw_bush(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv = ctx.canvas
    pal = ctx.palette
    base: RGB = obj.color if (obj is not None and obj.color is not None) else (0.2, 0.42, 0.2)
    light, mid, dark = _foliage_colors(ctx, base)
    soft_shadow(cv, x, y + h * 0.02, h * 0.55, h * 0.1, 0.3, pal.shadow)
    for i in range(int(10 * ctx.detail) + 4):
        bx = x + rng.uniform(-0.5, 0.5) * h
        by = y - rng.uniform(0.15, 0.55) * h
        br = rng.uniform(0.22, 0.4) * h
        col = mix(dark, light, clamp(0.5 + (y - by) / h + rng.uniform(-0.2, 0.2)))
        cv.ellipse(bx, by, br * cv.h / cv.w * 1.1, br * 0.8, col, opacity=0.9, feather=1.0)


def draw_rock(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv = ctx.canvas
    pal = ctx.palette
    base: RGB = obj.color if (obj is not None and obj.color is not None) else (0.42, 0.42, 0.45)
    if base[0] > base[2] + 0.05 and base[1] < base[0]:  # warm/colored rocks: tone down
        base = mix(base, (0.42, 0.42, 0.45), 0.5)
    light, dark = light_gradient(base, pal, 0.32)
    w = h * rng.uniform(1.1, 1.6)
    soft_shadow(cv, x, y + h * 0.03, w * 0.6, h * 0.16, 0.35, pal.shadow)
    # faceted rock: irregular polygon
    n = 7
    pts = []
    for i in range(n):
        ang = np.pi + i * np.pi / (n - 1)  # top half arc
        r = rng.uniform(0.75, 1.0)
        pts.append((x + np.cos(ang) * w * 0.5 * r, y + np.sin(ang) * h * r))
    pts += [(x + w * 0.5, y + h * 0.05), (x - w * 0.5, y + h * 0.05)]
    m = poly_mask(cv, pts, feather=0.9)
    lx = ctx.light_pos[0]
    mask_gradient(cv, m, light if lx > x else dark, dark if lx > x else light, 0.98)
    # facet highlights
    for _ in range(3):
        fx = x + rng.uniform(-0.3, 0.3) * w
        fy = y - rng.uniform(0.3, 0.8) * h
        cv.polygon([(fx, fy), (fx + w * rng.uniform(0.08, 0.18), fy + h * 0.1), (fx - w * 0.05, fy + h * 0.22)], light, 0.3, feather=1.0)
    # moss
    if rng.random() < 0.35:
        cv.ellipse(x + rng.uniform(-0.2, 0.2) * w, y - h * 0.75, w * 0.22 * cv.h / cv.w, h * 0.12, (0.25, 0.42, 0.2), 0.5, feather=1.5)


def draw_flower(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv = ctx.canvas
    pal = ctx.palette
    subtype = (obj.extra.get("subtype") or "flower").lower() if obj is not None else "flower"
    base: RGB = obj.color if (obj is not None and obj.color is not None) else (0.95, 0.45, 0.55)
    stem = (0.20, 0.42, 0.18)
    # stem
    top = (x + rng.uniform(-0.02, 0.02), y - h * 0.78)
    cv.polyline([(x, y), ((x + top[0]) / 2, y - h * 0.4), top], mix(stem, pal.light, 0.15), max(0.003, h * 0.035), opacity=0.95)
    # leaves
    for i in range(2):
        ly = y - h * (0.25 + 0.22 * i)
        side = rng.choice([-1, 1])
        lp = [(x, ly), (x + side * h * 0.22, ly - h * 0.06), (x + side * h * 0.30, ly - h * 0.14), (x + side * h * 0.10, ly - h * 0.12)]
        cv.polygon(lp, mix(stem, pal.light, 0.2), 0.95, feather=0.8)

    light, mid, dark = _foliage_colors(ctx, base)
    light = mix(light, (1, 1, 1), 0.25)
    if "sunflower" in subtype:
        # big yellow flower with brown centre
        petals = 14
        R = h * 0.26
        for i in range(petals):
            ang = 2 * np.pi * i / petals
            px = top[0] + np.cos(ang) * R * 0.62
            py = top[1] + np.sin(ang) * R * 0.62
            cv.ellipse(px, py, R * 0.34 * cv.h / cv.w, R * 0.16, mix((1.0, 0.82, 0.15), light, 0.3), angle=np.degrees(ang), opacity=0.97, feather=0.8)
        cv.circle(top[0], top[1], R * 0.36, (0.35, 0.2, 0.08), 0.98)
    elif "rose" in subtype:
        # layered petals
        R = h * 0.24
        for k in range(4):
            rr = R * (1 - k * 0.2)
            col = mix(dark, light, 0.35 + k * 0.15)
            pts = smooth_closed_blob(top[0], top[1], rr * cv.h / cv.w, rr, n=10, wobble=0.25, rng=rng)
            cv.polygon(pts, col, 0.95, feather=1.0)
        cv.circle(top[0], top[1], R * 0.22, mix(base, (0.3, 0.05, 0.1), 0.4), 0.9)
    else:
        petals = 6
        R = h * 0.22
        for i in range(petals):
            ang = 2 * np.pi * i / petals + rng.uniform(-0.1, 0.1)
            px = top[0] + np.cos(ang) * R * 0.55
            py = top[1] + np.sin(ang) * R * 0.55
            col = mix(mid, light, rng.uniform(0.1, 0.6))
            cv.ellipse(px, py, R * 0.42 * cv.h / cv.w, R * 0.24, col, angle=np.degrees(ang), opacity=0.96, feather=0.8)
        cv.circle(top[0], top[1], R * 0.26, mix((1.0, 0.85, 0.25), pal.light, 0.2), 0.98)
        cv.circle(top[0], top[1], R * 0.13, (0.75, 0.5, 0.1), 0.9)


def draw_mushroom(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv = ctx.canvas
    pal = ctx.palette
    cap: RGB = obj.color if (obj is not None and obj.color is not None) else (0.85, 0.2, 0.15)
    stem = (0.92, 0.88, 0.80)
    soft_shadow(cv, x, y + h * 0.01, h * 0.4, h * 0.06, 0.3, pal.shadow)
    cv.rounded_rect(x - h * 0.10, y - h * 0.5, x + h * 0.10, y, h * 0.09, mix(stem, pal.shadow, 0.15), 0.98)
    m = poly_mask(cv, [(x - h * 0.42, y - h * 0.45), (x - h * 0.3, y - h * 0.72), (x, y - h * 0.85), (x + h * 0.3, y - h * 0.72),
                       (x + h * 0.42, y - h * 0.45), (x, y - h * 0.4)], feather=0.9)
    light, dark = light_gradient(cap, pal, 0.35)
    mask_gradient(cv, m, light, dark, 0.98)
    for _ in range(5):
        cv.circle(x + rng.uniform(-0.28, 0.28) * h, y - h * rng.uniform(0.5, 0.76), h * rng.uniform(0.025, 0.05), (0.98, 0.95, 0.88), 0.9)


def draw_grass_cluster(ctx: RenderContext, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv = ctx.canvas
    pal = ctx.palette
    for _ in range(7):
        gx = x + rng.uniform(-0.03, 0.03)
        col = mix(pal.ground_top, pal.ground_bottom, rng.uniform(0.2, 0.8))
        cv.line(gx, y, gx + rng.uniform(-0.02, 0.02), y - h * rng.uniform(0.6, 1.2), mix(col, pal.light, 0.15), h * 0.08, opacity=0.85)
