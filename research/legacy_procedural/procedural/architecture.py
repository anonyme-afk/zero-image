"""Architecture generators: castle, house, tower, lighthouse, windmill, temple, pagoda,
church, bridge, pyramid, skyscraper, ruins, statue, fountain, gate, wall."""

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
)
from zero_image.rendering.color import RGB, adjust_hsv, mix, shade


def _stone(c: RGB, ctx: RenderContext, amount: float = 0.35) -> RGB:
    """Desaturate a colour toward stone."""
    stone = mix((0.62, 0.61, 0.60), ctx.palette.shadow, 0.18)
    return mix(c, stone, amount)


def _wall(cv, ctx, x0, x1, ytop, ybot, color, feather=0.8, opacity=0.99):
    m = poly_mask(cv, [(x0, ytop), (x1, ytop), (x1, ybot), (x0, ybot)], feather=feather)
    lx = ctx.light_pos[0]
    hi, lo = light_gradient(color, ctx.palette, 0.22)
    left, right = (hi, lo) if lx < (x0 + x1) / 2 else (lo, hi)
    mask_gradient_h(cv, m, left, right, opacity)
    return m


def _windows(cv, ctx, x0, y0, x1, y1, cols, rows, *, frame: RGB, dark: RGB, lit: RGB, lit_prob: float,
             rng: np.random.Generator, arch: bool = False, gap_x: float = 0.22, gap_y: float = 0.24,
             glow_radius: float = 0.0) -> None:
    bw = (x1 - x0) / cols
    bh = (y1 - y0) / rows
    ww = bw * (1 - gap_x)
    wh = bh * (1 - gap_y)
    for r in range(rows):
        for c in range(cols):
            wx = x0 + c * bw + (bw - ww) / 2
            wy = y0 + r * bh + (bh - wh) / 2
            is_lit = rng.random() < lit_prob
            cv.rect(wx - ww * 0.12, wy - wh * 0.08, wx + ww * 1.12, wy + wh * 1.08, frame, opacity=0.9, feather=0.5)
            if is_lit:
                cv.rect(wx, wy, wx + ww, wy + wh, lit, opacity=0.96, mode="normal", feather=0.5)
                cv.rect(wx, wy, wx + ww, wy + wh, lit, opacity=0.5, mode="screen", feather=0.5)
                if glow_radius > 0:
                    glow(cv, wx + ww / 2, wy + wh / 2, glow_radius, lit, 0.35, "screen", power=2.0)
            else:
                cv.rect(wx, wy, wx + ww, wy + wh, dark, opacity=0.95, feather=0.5)
            if arch:
                cv.ellipse(wx + ww / 2, wy, ww / 2, wh * 0.22, frame, opacity=0.0)
            # mullion
            cv.line(wx + ww / 2, wy, wx + ww / 2, wy + wh, frame, max(0.0015, ww * 0.04), opacity=0.55)


def _battlements(cv, x0, x1, y, h, color, merlons: int = 6, merlon_w: float | None = None, opacity: float = 0.98):
    span = x1 - x0
    mw = merlon_w or span / (merlons * 2 - 1)
    for i in range(merlons):
        mx = x0 + i * mw * 2
        cv.rect(mx, y - h, min(x1, mx + mw), y + 0.002, color, opacity, feather=0.6)


def _contact_shadow(cv, ctx, x, y, w, h=0.03, opacity=0.4):
    soft_shadow(cv, x, y, w, h, opacity * (1 - 0.4 * ctx.palette.darkness), ctx.palette.shadow)


# ---------------------------------------------------------------------- castle
def draw_castle(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv, pal = ctx.canvas, ctx.palette
    base = _stone(obj.color if (obj is not None and obj.color is not None) else (0.66, 0.64, 0.62), ctx, 0.35)
    hi, lo = light_gradient(base, pal, 0.22)
    dark = mix(base, pal.shadow, 0.5)
    night = pal.darkness > 0.45
    lit_prob = 0.55 if night else 0.05
    lit_col = mix((1.0, 0.78, 0.4), pal.accent, 0.25)
    W = h * 1.55
    _contact_shadow(cv, ctx, x, y, W * 0.62, h * 0.07, 0.45)
    # rock / hill base
    cv.polygon([(x - W * 0.62, y + h * 0.02), (x - W * 0.45, y - h * 0.06), (x, y - h * 0.09), (x + W * 0.45, y - h * 0.06),
                (x + W * 0.62, y + h * 0.02)], mix(pal.mountain_near, pal.ground_bottom, 0.4), 0.95, feather=1.5)
    # curtain wall
    wall_top = y - h * 0.42
    _wall(cv, ctx, x - W * 0.5, x + W * 0.5, wall_top, y - h * 0.02, base)
    _battlements(cv, x - W * 0.5, x + W * 0.5, wall_top, h * 0.055, hi, merlons=13)
    # stone courses
    for i in range(5):
        yy = wall_top + (y - wall_top) * (i + 0.5) / 5
        cv.line(x - W * 0.5, yy, x + W * 0.5, yy, dark, h * 0.006, opacity=0.28)
    # central keep
    keep_w = W * 0.36
    keep_top = y - h * 0.80
    _wall(cv, ctx, x - keep_w / 2, x + keep_w / 2, keep_top, y - h * 0.02, mix(base, hi, 0.15))
    _battlements(cv, x - keep_w / 2, x + keep_w / 2, keep_top, h * 0.06, hi, merlons=6)
    # keep roof (pointed)
    cv.polygon([(x - keep_w * 0.52, keep_top - h * 0.055), (x, keep_top - h * 0.20), (x + keep_w * 0.52, keep_top - h * 0.055)],
               mix(pal.accent, pal.shadow, 0.45), 0.97, feather=0.8)
    # flag
    fx, fy = x, keep_top - h * 0.20
    cv.line(fx, fy, fx, fy - h * 0.10, dark, h * 0.012)
    flag_col = pal.accent
    wave = [(fx, fy - h * 0.10), (fx + h * 0.05, fy - h * 0.088), (fx + h * 0.10, fy - h * 0.10),
            (fx + h * 0.075, fy - h * 0.06), (fx, fy - h * 0.055)]
    cv.polygon(wave, flag_col, 0.95, feather=0.7)
    # keep windows
    _windows(cv, ctx, x - keep_w * 0.36, keep_top + h * 0.09, x + keep_w * 0.36, y - h * 0.30, 3, 2, frame=dark,
             dark=mix(pal.shadow, (0.1, 0.12, 0.2), 0.4), lit=lit_col, lit_prob=lit_prob, rng=rng, gap_x=0.3, gap_y=0.35)
    # corner towers
    for side in (-1, 1):
        tx = x + side * W * 0.47
        tw = W * 0.15
        th = h * 0.66 if side < 0 else h * 0.72
        top = y - th
        _wall(cv, ctx, tx - tw / 2, tx + tw / 2, top, y - h * 0.02, mix(base, hi if side * (1 if ctx.light_pos[0] > x else -1) > 0 else lo, 0.15))
        _battlements(cv, tx - tw * 0.62, tx + tw * 0.62, top, h * 0.05, hi, merlons=4)
        # conical roof
        roof = mix(pal.accent2, pal.shadow, 0.45) if side > 0 else mix(pal.accent, pal.shadow, 0.4)
        cv.polygon([(tx - tw * 0.68, top - h * 0.04), (tx, top - h * 0.20), (tx + tw * 0.68, top - h * 0.04)], roof, 0.97, feather=0.8)
        cv.line(tx, top - h * 0.20, tx, top - h * 0.26, dark, h * 0.01)
        # tower windows (arrow slits)
        for k in range(2):
            wy = top + (y - top) * (0.22 + 0.32 * k)
            ww = tw * 0.16
            is_lit = rng.random() < lit_prob
            cv.rect(tx - ww / 2, wy, tx + ww / 2, wy + h * 0.07, lit_col if is_lit else mix(pal.shadow, (0.1, 0.12, 0.2), 0.4), 0.92, feather=0.5)
            if is_lit:
                glow(cv, tx, wy + h * 0.035, 0.09, lit_col, 0.3, "screen")
    # gate
    gw, gh = W * 0.16, h * 0.22
    gate_m = poly_mask(cv, [(x - gw / 2, y - h * 0.02), (x - gw / 2, y - h * 0.02 - gh * 0.72),
                            (x - gw * 0.3, y - h * 0.02 - gh * 0.95), (x + gw * 0.3, y - h * 0.02 - gh * 0.95),
                            (x + gw / 2, y - h * 0.02 - gh * 0.72), (x + gw / 2, y - h * 0.02)], feather=0.8)
    cv.paint_mask(gate_m, mix(pal.shadow, (0.06, 0.05, 0.05), 0.4), 0.96)
    for k in range(3):
        gx = x - gw / 2 + gw * (k + 1) / 4
        cv.line(gx, y - h * 0.02 - gh * 0.9, gx, y - h * 0.02, dark, h * 0.008, opacity=0.6)
    if night:
        glow(cv, x, y - h * 0.12, 0.14, lit_col, 0.3, "screen")


# ----------------------------------------------------------------------- house
def draw_house(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv, pal = ctx.canvas, ctx.palette
    subtype = (obj.extra.get("subtype") or "house").lower() if obj is not None else "house"
    wall_col = obj.color if (obj is not None and obj.color is not None) else (0.82, 0.76, 0.66)
    if wall_col[2] > wall_col[0] + 0.1:  # avoid weird blue walls: tone down
        wall_col = mix(wall_col, (0.8, 0.74, 0.66), 0.55)
    hi, lo = light_gradient(wall_col, pal, 0.2)
    night = pal.darkness > 0.45
    lit_prob = 0.75 if night else 0.04
    lit_col = mix((1.0, 0.80, 0.45), pal.accent, 0.2)
    W = h * (0.95 if subtype not in ("mansion", "villa") else 1.3)
    _contact_shadow(cv, ctx, x, y, W * 0.62, h * 0.06, 0.4)
    wall_top = y - h * 0.60
    # walls
    m = _wall(cv, ctx, x - W / 2, x + W / 2, wall_top, y - h * 0.015, wall_col)
    if subtype in ("cabin", "log cabin", "lodge", "hut", "chalet"):
        # horizontal logs
        for i in range(7):
            yy = wall_top + (y - wall_top) * (i + 0.5) / 7
            cv.line(x - W / 2, yy, x + W / 2, yy, mix(wall_col, pal.shadow, 0.45), h * 0.014, opacity=0.4)
    # roof
    roof_col = mix(pal.accent, pal.shadow, 0.55) if rng.random() < 0.5 else (0.30, 0.20, 0.16)
    if subtype in ("hut", "cottage"):
        roof_col = mix((0.75, 0.62, 0.30), pal.shadow, 0.35)  # thatch
    roof_h = h * 0.32
    if subtype == "mansion":
        roof_h = h * 0.22
    roof_pts = [(x - W * 0.58, wall_top + h * 0.01), (x, wall_top - roof_h), (x + W * 0.58, wall_top + h * 0.01)]
    rm = poly_mask(cv, roof_pts, feather=0.8)
    rhi, rlo = light_gradient(roof_col, pal, 0.28)
    mask_gradient_h(cv, rm, rhi if ctx.light_pos[0] < x else rlo, rlo if ctx.light_pos[0] < x else rhi, 0.98)
    # roof snow
    if ctx.spec.weather == "snow" or ctx.spec.environment == "snow":
        snow_pts = [(x - W * 0.60, wall_top + h * 0.015), (x, wall_top - roof_h - h * 0.012), (x + W * 0.60, wall_top + h * 0.015),
                    (x + W * 0.5, wall_top + h * 0.03), (x, wall_top - roof_h + h * 0.05), (x - W * 0.5, wall_top + h * 0.03)]
        cv.polygon(snow_pts, (0.94, 0.96, 1.0), 0.92, feather=1.0)
    # chimney
    if rng.random() < 0.75:
        chx = x + rng.uniform(0.12, 0.3) * W
        cv.rect(chx - W * 0.05, wall_top - roof_h * 0.78, chx + W * 0.05, wall_top - roof_h * 0.1, mix(roof_col, pal.shadow, 0.3), 0.96)
        # smoke
        for k in range(4):
            cv.circle(chx + np.sin(k * 1.3) * 0.02, wall_top - roof_h * 0.85 - k * 0.035, 0.018 + k * 0.008, (0.85, 0.85, 0.88), 0.22 - k * 0.04)
    # door
    dw, dh = W * 0.14, h * 0.20
    cv.rect(x - dw / 2, y - h * 0.015 - dh, x + dw / 2, y - h * 0.015, mix((0.35, 0.22, 0.14), pal.shadow, 0.3), 0.96)
    cv.circle(x + dw * 0.25, y - h * 0.015 - dh * 0.5, h * 0.008, (0.9, 0.8, 0.4), 0.9)
    # windows
    rows = 2 if h > 0.26 else 1
    cols = 3 if W > h * 1.0 else 2
    _windows(cv, ctx, x - W * 0.40, wall_top + h * 0.07, x + W * 0.40, y - h * 0.26, cols, rows, frame=mix(wall_col, pal.shadow, 0.55),
             dark=mix(pal.shadow, (0.15, 0.2, 0.3), 0.4), lit=lit_col, lit_prob=lit_prob, rng=rng, gap_x=0.25, gap_y=0.3, glow_radius=0.06)
    # warm glow from door/windows at night
    if night:
        glow(cv, x, y - h * 0.3, h * 0.55, lit_col, 0.18, "screen")


# ----------------------------------------------------------------------- tower
def draw_tower(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv, pal = ctx.canvas, ctx.palette
    base = _stone(obj.color if (obj is not None and obj.color is not None) else (0.62, 0.62, 0.66), ctx, 0.35)
    hi, lo = light_gradient(base, pal, 0.22)
    night = pal.darkness > 0.45
    W = h * 0.34
    _contact_shadow(cv, ctx, x, y, W * 0.9, h * 0.05, 0.4)
    top = y - h * 0.78
    _wall(cv, ctx, x - W / 2, x + W / 2, top, y - h * 0.01, base)
    _battlements(cv, x - W * 0.62, x + W * 0.62, top, h * 0.045, hi, merlons=5)
    # spire roof
    cv.polygon([(x - W * 0.7, top - h * 0.03), (x, top - h * 0.22), (x + W * 0.7, top - h * 0.03)],
               mix(pal.accent2, pal.shadow, 0.45), 0.97, feather=0.8)
    cv.line(x, top - h * 0.22, x, top - h * 0.27, mix(pal.shadow, base, 0.3), h * 0.012)
    _windows(cv, ctx, x - W * 0.3, top + h * 0.08, x + W * 0.3, y - h * 0.08, 1, 3, frame=mix(base, pal.shadow, 0.5),
             dark=mix(pal.shadow, (0.1, 0.14, 0.24), 0.4), lit=mix((1.0, 0.8, 0.45), pal.accent, 0.2),
             lit_prob=0.6 if night else 0.03, rng=rng, gap_x=0.35, gap_y=0.35, glow_radius=0.07)


# ------------------------------------------------------------------- lighthouse
def draw_lighthouse(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv, pal = ctx.canvas, ctx.palette
    W = h * 0.26
    night = pal.darkness > 0.4
    _contact_shadow(cv, ctx, x, y, W * 1.2, h * 0.05, 0.4)
    # rocky base
    cv.polygon([(x - W * 1.3, y + 0.01), (x - W * 0.9, y - h * 0.06), (x + W * 0.8, y - h * 0.07), (x + W * 1.3, y + 0.01)],
               mix(pal.mountain_near, (0.3, 0.3, 0.32), 0.5), 0.95, feather=1.0)
    # tapered striped tower
    top = y - h * 0.74
    n = 6
    for i in range(n):
        t0, t1 = i / n, (i + 1) / n
        ya, yb = y - h * 0.05 - (h * 0.69) * t0, y - h * 0.05 - (h * 0.69) * t1
        wa, wb = W * (1 - 0.38 * t0), W * (1 - 0.38 * t1)
        col = (0.93, 0.93, 0.94) if i % 2 == 0 else (0.78, 0.16, 0.14)
        col = mix(col, pal.light, 0.08)
        m = poly_mask(cv, [(x - wa / 2, ya), (x + wa / 2, ya), (x + wb / 2, yb), (x - wb / 2, yb)], feather=0.6)
        lx = ctx.light_pos[0]
        hi, lo = light_gradient(col, pal, 0.2)
        mask_gradient_h(cv, m, hi if lx < x else lo, lo if lx < x else hi, 0.99)
    # gallery + lantern room
    gw = W * 0.86
    cv.rect(x - gw, top - h * 0.012, x + gw, top + h * 0.008, (0.2, 0.2, 0.24), 0.98)
    cv.rect(x - gw * 0.62, top - h * 0.085, x + gw * 0.62, top - h * 0.012, mix(pal.shadow, (0.15, 0.18, 0.22), 0.5), 0.98)
    lamp_col = (1.0, 0.93, 0.65)
    cv.rect(x - gw * 0.42, top - h * 0.072, x + gw * 0.42, top - h * 0.024, lamp_col, 0.95, mode="screen" if night else "normal")
    cv.polygon([(x - gw * 0.72, top - h * 0.085), (x, top - h * 0.135), (x + gw * 0.72, top - h * 0.085)], (0.55, 0.12, 0.12), 0.97)
    if night:
        glow(cv, x, top - h * 0.05, 0.22, lamp_col, 0.75, "screen", power=1.8)
        # rotating beams
        for side in (-1, 1):
            beam = poly_mask(cv, [(x, top - h * 0.05), (x + side * 0.9, top - h * 0.20), (x + side * 0.9, top + h * 0.04)], feather=16.0)
            cv.paint_mask(beam * 0.45, lamp_col, 0.3, "screen")


# --------------------------------------------------------------------- windmill
def draw_windmill(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv, pal = ctx.canvas, ctx.palette
    base = obj.color if (obj is not None and obj.color is not None) else (0.78, 0.70, 0.58)
    base = mix(base, (0.78, 0.70, 0.58), 0.5)
    hi, lo = light_gradient(base, pal, 0.2)
    _contact_shadow(cv, ctx, x, y, h * 0.35, h * 0.05, 0.4)
    W = h * 0.34
    top = y - h * 0.62
    m = poly_mask(cv, [(x - W * 0.58, y - h * 0.01), (x - W * 0.36, top), (x + W * 0.36, top), (x + W * 0.58, y - h * 0.01)], feather=0.8)
    lx = ctx.light_pos[0]
    mask_gradient_h(cv, m, hi if lx < x else lo, lo if lx < x else hi, 0.98)
    # cap
    cv.polygon([(x - W * 0.44, top + h * 0.01), (x, top - h * 0.14), (x + W * 0.44, top + h * 0.01)], mix(pal.accent, pal.shadow, 0.5), 0.97)
    cv.rect(x - W * 0.09, y - h * 0.14, x + W * 0.09, y - h * 0.01, mix((0.35, 0.22, 0.14), pal.shadow, 0.3), 0.95)
    cv.rect(x - W * 0.06, top + h * 0.06, x + W * 0.06, top + h * 0.14, mix(pal.shadow, (0.15, 0.2, 0.3), 0.3), 0.9)
    # blades
    hub = (x, top + h * 0.02)
    ang0 = rng.uniform(0, np.pi / 2)
    for i in range(4):
        ang = ang0 + i * np.pi / 2
        ex, ey = hub[0] + np.cos(ang) * h * 0.36, hub[1] + np.sin(ang) * h * 0.36
        cv.line(hub[0], hub[1], ex, ey, mix((0.4, 0.3, 0.2), pal.shadow, 0.2), h * 0.02)
        # sail lattice
        nx, ny = -np.sin(ang), np.cos(ang)
        p1 = (hub[0] + np.cos(ang) * h * 0.1, hub[1] + np.sin(ang) * h * 0.1)
        sail = [p1, (ex, ey), (ex + nx * h * 0.075, ey + ny * h * 0.075), (p1[0] + nx * h * 0.075, p1[1] + ny * h * 0.075)]
        cv.polygon(sail, (0.92, 0.88, 0.78), 0.88, feather=0.7)
        cv.polyline(sail, mix((0.4, 0.3, 0.2), pal.shadow, 0.2), h * 0.008, closed=True, opacity=0.8)
    cv.circle(hub[0], hub[1], h * 0.03, mix((0.35, 0.25, 0.18), pal.shadow, 0.2), 0.98)


# ---------------------------------------------------------------------- temple
def draw_temple(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv, pal = ctx.canvas, ctx.palette
    base = _stone(obj.color if (obj is not None and obj.color is not None) else (0.88, 0.86, 0.80), ctx, 0.25)
    hi, lo = light_gradient(base, pal, 0.22)
    _contact_shadow(cv, ctx, x, y, h * 0.7, h * 0.05, 0.4)
    W = h * 1.25
    # stylobate steps
    for i in range(3):
        ww = W * (1.0 - i * 0.07)
        yy = y - h * 0.02 - i * h * 0.035
        cv.rect(x - ww / 2, yy - h * 0.035, x + ww / 2, yy, mix(base, pal.shadow, 0.18 + i * 0.06), 0.98)
    col_base = y - h * 0.02 - 3 * h * 0.035
    col_top = col_base - h * 0.42
    n_cols = 6
    cw = W * 0.055
    for i in range(n_cols):
        cx = x - W * 0.44 + i * (W * 0.88 / (n_cols - 1))
        # fluted column
        m = poly_mask(cv, [(cx - cw / 2, col_base), (cx - cw * 0.42, col_top), (cx + cw * 0.42, col_top), (cx + cw / 2, col_base)], feather=0.6)
        lx = ctx.light_pos[0]
        mask_gradient_h(cv, m, hi if lx < cx else lo, lo if lx < cx else hi, 0.98)
        cv.rect(cx - cw * 0.75, col_top - h * 0.025, cx + cw * 0.75, col_top, hi, 0.98)
    # entablature
    cv.rect(x - W * 0.5, col_top - h * 0.08, x + W * 0.5, col_top - h * 0.02, mix(base, hi, 0.2), 0.98)
    cv.rect(x - W * 0.5, col_top - h * 0.10, x + W * 0.5, col_top - h * 0.08, mix(base, lo, 0.3), 0.98)
    # pediment
    cv.polygon([(x - W * 0.52, col_top - h * 0.10), (x, col_top - h * 0.30), (x + W * 0.52, col_top - h * 0.10)],
               mix(base, hi, 0.3), 0.98, feather=0.8)
    cv.polygon([(x - W * 0.40, col_top - h * 0.115), (x, col_top - h * 0.255), (x + W * 0.40, col_top - h * 0.115)],
               mix(base, lo, 0.25), 0.9, feather=0.8)


def draw_pagoda(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv, pal = ctx.canvas, ctx.palette
    base = obj.color if (obj is not None and obj.color is not None) else (0.72, 0.16, 0.14)
    base = mix(base, (0.72, 0.16, 0.14), 0.55)
    hi, lo = light_gradient(base, pal, 0.2)
    _contact_shadow(cv, ctx, x, y, h * 0.6, h * 0.05, 0.4)
    tiers = 4
    w0 = h * 1.05
    for i in range(tiers):
        t = i / tiers
        ww = w0 * (1 - 0.2 * i)
        yb = y - h * 0.02 - t * h * 0.72
        yt = yb - h * 0.17
        # walls
        m = _wall(cv, ctx, x - ww * 0.34, x + ww * 0.34, yt + h * 0.02, yb, mix(base, hi, 0.08))
        # roof: wide curved eaves
        roof_col = mix((0.15, 0.20, 0.22), pal.accent2, 0.2)
        pts = [(x - ww * 0.62, yt + h * 0.045), (x - ww * 0.52, yt + h * 0.01), (x - ww * 0.22, yt - h * 0.035), (x + ww * 0.22, yt - h * 0.035),
               (x + ww * 0.52, yt + h * 0.01), (x + ww * 0.62, yt + h * 0.045), (x + ww * 0.5, yt + h * 0.035), (x - ww * 0.5, yt + h * 0.035)]
        cv.polygon(pts, roof_col, 0.98, feather=0.7)
        cv.line(x - ww * 0.62, yt + h * 0.045, x - ww * 0.55, yt + h * 0.062, roof_col, h * 0.012)
        cv.line(x + ww * 0.62, yt + h * 0.045, x + ww * 0.55, yt + h * 0.062, roof_col, h * 0.012)
        # windows/door
        if i == 0:
            cv.rect(x - ww * 0.08, yb - h * 0.11, x + ww * 0.08, yb, mix(pal.shadow, (0.1, 0.06, 0.05), 0.4), 0.95)
        else:
            cv.rect(x - ww * 0.06, yt + h * 0.06, x + ww * 0.06, yt + h * 0.12, mix((1.0, 0.8, 0.45), pal.accent, 0.2), 0.9)
    # spire
    top = y - h * 0.02 - 0.75 * h * 0.72
    cv.line(x, top - h * 0.02, x, top - h * 0.18, (0.75, 0.6, 0.2), h * 0.02)
    for k in range(3):
        cv.circle(x, top - h * 0.06 - k * h * 0.035, h * 0.016, (0.85, 0.68, 0.22), 0.95)


def draw_church(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv, pal = ctx.canvas, ctx.palette
    base = _stone(obj.color if (obj is not None and obj.color is not None) else (0.82, 0.80, 0.76), ctx, 0.3)
    hi, lo = light_gradient(base, pal, 0.2)
    _contact_shadow(cv, ctx, x, y, h * 0.8, h * 0.05, 0.4)
    night = pal.darkness > 0.45
    W = h * 1.15
    # nave
    nave_top = y - h * 0.42
    _wall(cv, ctx, x - W * 0.5, x + W * 0.18, nave_top, y - h * 0.015, base)
    cv.polygon([(x - W * 0.52, nave_top + 0.005), (x - W * 0.16, nave_top - h * 0.16), (x + W * 0.20, nave_top + 0.005)],
               mix(pal.accent, pal.shadow, 0.55), 0.98)
    # tower + steeple (right)
    tx = x + W * 0.34
    tw = W * 0.28
    ttop = y - h * 0.78
    _wall(cv, ctx, tx - tw / 2, tx + tw / 2, ttop, y - h * 0.015, mix(base, hi, 0.1))
    cv.polygon([(tx - tw * 0.58, ttop + 0.005), (tx, ttop - h * 0.24), (tx + tw * 0.58, ttop + 0.005)],
               mix(pal.accent2, pal.shadow, 0.5), 0.98)
    cv.line(tx, ttop - h * 0.24, tx, ttop - h * 0.31, (0.85, 0.75, 0.4), h * 0.014)
    cv.line(tx - h * 0.025, ttop - h * 0.285, tx + h * 0.025, ttop - h * 0.285, (0.85, 0.75, 0.4), h * 0.014)
    lit_col = mix((1.0, 0.8, 0.45), pal.accent, 0.2)
    _windows(cv, ctx, x - W * 0.42, nave_top + h * 0.08, x + W * 0.10, y - h * 0.12, 4, 1, frame=mix(base, pal.shadow, 0.5),
             dark=mix(pal.shadow, (0.12, 0.16, 0.3), 0.4), lit=lit_col, lit_prob=0.65 if night else 0.05, rng=rng,
             gap_x=0.3, gap_y=0.25, glow_radius=0.07)
    # rose window
    cv.circle(tx, ttop + h * 0.12, h * 0.055, mix(pal.shadow, (0.15, 0.2, 0.35), 0.3), 0.95)
    cv.ellipse_stroke(tx, ttop + h * 0.12, h * 0.055 * cv.h / cv.w, h * 0.055, mix(base, pal.shadow, 0.4), h * 0.012)
    if night:
        cv.circle(tx, ttop + h * 0.12, h * 0.04, lit_col, 0.85, mode="screen")
    # door
    cv.rect(x - W * 0.34, y - h * 0.17, x - W * 0.20, y - h * 0.015, mix((0.3, 0.2, 0.12), pal.shadow, 0.3), 0.95)


# ---------------------------------------------------------------------- bridge
def draw_bridge(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    """Stone arch bridge; y is the water level at the bridge deck."""
    cv, pal = ctx.canvas, ctx.palette
    base = _stone(obj.color if (obj is not None and obj.color is not None) else (0.60, 0.58, 0.56), ctx, 0.35)
    hi, lo = light_gradient(base, pal, 0.2)
    W = h * 2.4
    deck_y = y
    thick = h * 0.14
    # deck
    cv.rect(x - W / 2, deck_y - thick, x + W / 2, deck_y, mix(base, hi, 0.15), 0.98)
    cv.rect(x - W / 2, deck_y - thick - h * 0.04, x + W / 2, deck_y - thick, mix(base, hi, 0.25), 0.95)
    # arches: draw piers and curved underside using polygon with arch cutouts
    n = 3
    span = W / n
    for i in range(n):
        cx = x - W / 2 + span * (i + 0.5)
        # pier on each side
        for px in (cx - span / 2, cx + span / 2):
            if i == n - 1 and px > x + W / 2 - 0.01:
                continue
            cv.rect(px - span * 0.06, deck_y - thick * 0.3, px + span * 0.06, deck_y + h * 0.22, mix(base, lo, 0.2), 0.97)
        # arch ring
        pts = []
        rw, rh = span * 0.46, thick * 2.0
        for k in range(13):
            ang = np.pi + k * np.pi / 12
            pts.append((cx + np.cos(ang) * rw, deck_y + np.sin(ang) * rh * 0.9))
        cv.polyline(pts, hi, h * 0.045, opacity=0.95)
        # underside shadow
        cv.polyline([(p[0], p[1] + h * 0.02) for p in pts], lo, h * 0.025, opacity=0.5)
    # reflection hint
    refl = poly_mask(cv, [(x - W / 2, deck_y), (x + W / 2, deck_y), (x + W * 0.45, deck_y + h * 0.35), (x - W * 0.45, deck_y + h * 0.35)], feather=4.0)
    cv.paint_mask(refl * 0.35, base, 0.35, "screen")


def draw_pyramid(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv, pal = ctx.canvas, ctx.palette
    base = obj.color if (obj is not None and obj.color is not None) else (0.86, 0.72, 0.46)
    base = mix(base, (0.86, 0.72, 0.46), 0.45)
    hi, lo = light_gradient(base, pal, 0.3)
    _contact_shadow(cv, ctx, x, y, h * 0.9, h * 0.06, 0.45)
    W = h * 1.5
    apex = (x + rng.uniform(-0.02, 0.02), y - h)
    lx = ctx.light_pos[0]
    left_col, right_col = (hi, lo) if lx > x else (lo, hi)
    cv.polygon([apex, (x - W * 0.5, y), (x, y + h * 0.02)], left_col, 0.98, feather=0.8)
    cv.polygon([apex, (x + W * 0.5, y), (x, y + h * 0.02)], right_col, 0.98, feather=0.8)
    # stone courses
    for i in range(1, 9):
        t = i / 9
        yy = y - h * (1 - t) + h * 0.02 * t
        hw = W * 0.5 * t
        cv.line(apex[0] - hw, yy, apex[0] + hw, yy, mix(base, pal.shadow, 0.5), h * 0.005, opacity=0.3)
    # capstone highlight
    cv.polygon([apex, (apex[0] - h * 0.05, apex[1] + h * 0.08), (apex[0] + h * 0.05, apex[1] + h * 0.08)], (1.0, 0.92, 0.65), 0.5, feather=1.0)


def draw_skyscraper(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv, pal = ctx.canvas, ctx.palette
    glass = obj.color if (obj is not None and obj.color is not None) else (0.45, 0.62, 0.80)
    glass = mix(glass, (0.42, 0.58, 0.78), 0.5)
    hi, lo = light_gradient(glass, pal, 0.3)
    night = pal.darkness > 0.45
    W = h * rng.uniform(0.34, 0.46)
    _contact_shadow(cv, ctx, x, y, W * 0.8, h * 0.04, 0.4)
    m = _wall(cv, ctx, x - W / 2, x + W / 2, y - h, y - h * 0.01, glass)
    # facade sheen
    sheen = poly_mask(cv, [(x - W * 0.5, y - h * 0.95), (x - W * 0.15, y - h * 0.95), (x - W * 0.5, y - h * 0.2)], feather=3.0)
    cv.paint_mask(sheen * 0.35, hi, 0.5, "screen")
    # window bands
    rows = int(h / 0.022)
    cols = max(3, int(W / 0.025))
    lit_col = mix((1.0, 0.86, 0.55), pal.accent, 0.15)
    for r in range(rows):
        yy = y - h + (r + 0.35) * (h * 0.92 / rows)
        for c in range(cols):
            if rng.random() < 0.25:
                continue
            wx = x - W * 0.42 + c * (W * 0.84 / cols)
            ww = W * 0.84 / cols * 0.62
            wh = h * 0.92 / rows * 0.5
            if night and rng.random() < 0.42:
                cv.rect(wx, yy, wx + ww, yy + wh, lit_col, rng.uniform(0.55, 0.95), mode="screen", feather=0.3)
            else:
                col = mix(glass, pal.sky_horizon, 0.35) if not night else mix(glass, pal.shadow, 0.5)
                cv.rect(wx, yy, wx + ww, yy + wh, col, 0.5, feather=0.3)
    # top
    if rng.random() < 0.6:
        cv.polygon([(x - W * 0.5, y - h + 0.002), (x, y - h - h * 0.12), (x + W * 0.5, y - h + 0.002)], mix(glass, pal.shadow, 0.4), 0.97)
        cv.line(x, y - h * 1.12, x, y - h * 1.22, mix(glass, pal.shadow, 0.5), h * 0.012)
        if night:
            cv.circle(x, y - h * 1.22, 0.006, (1.0, 0.25, 0.2), 0.95, mode="screen")
            glow(cv, x, y - h * 1.22, 0.04, (1.0, 0.25, 0.2), 0.6, "screen")


def draw_ruins(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv, pal = ctx.canvas, ctx.palette
    base = _stone(obj.color if (obj is not None and obj.color is not None) else (0.66, 0.62, 0.56), ctx, 0.35)
    hi, lo = light_gradient(base, pal, 0.2)
    _contact_shadow(cv, ctx, x, y, h * 0.75, h * 0.06, 0.42)
    W = h * 1.4
    # broken walls
    for side in (-1, 1):
        wx = x + side * W * 0.28
        ww = W * 0.32
        top_l = y - h * rng.uniform(0.45, 0.75)
        top_r = y - h * rng.uniform(0.3, 0.6)
        pts = [(wx - ww / 2, y), (wx - ww / 2, top_l), (wx - ww * 0.2, top_l - h * 0.03), (wx, top_r + h * 0.05),
               (wx + ww * 0.15, top_r), (wx + ww / 2, top_r - h * 0.04), (wx + ww / 2, y)]
        m = poly_mask(cv, pts, feather=0.8)
        mask_gradient_h(cv, m, hi if ctx.light_pos[0] < wx else lo, lo if ctx.light_pos[0] < wx else hi, 0.98)
        # stone lines
        for k in range(6):
            yy = y - (y - top_r) * (k + 0.5) / 6
            cv.line(wx - ww / 2, yy, wx + ww / 2, yy, mix(base, pal.shadow, 0.5), h * 0.006, opacity=0.3)
    # broken arch
    arch_pts = []
    for k in range(11):
        ang = np.pi + k * np.pi / 10
        arch_pts.append((x + np.cos(ang) * W * 0.26, y - h * 0.55 + np.sin(ang) * h * 0.25))
    cv.polyline(arch_pts[:8], hi, h * 0.05, opacity=0.95)
    # rubble
    for _ in range(5):
        cv.ellipse(x + rng.uniform(-0.4, 0.4) * W, y + rng.uniform(-0.01, 0.02), h * rng.uniform(0.03, 0.07), h * rng.uniform(0.02, 0.04),
                   mix(base, lo, 0.3), 0.95)
    # ivy
    for _ in range(4):
        ix = x + rng.uniform(-0.45, 0.45) * W
        cv.line(ix, y - h * rng.uniform(0.1, 0.4), ix + rng.uniform(-0.02, 0.02), y - h * 0.05, (0.2, 0.4, 0.18), h * 0.016, opacity=0.6)


def draw_statue(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv, pal = ctx.canvas, ctx.palette
    base = obj.color if (obj is not None and obj.color is not None) else (0.72, 0.70, 0.66)
    base = mix(base, (0.72, 0.70, 0.66), 0.4)
    hi, lo = light_gradient(base, pal, 0.3)
    _contact_shadow(cv, ctx, x, y, h * 0.3, h * 0.05, 0.4)
    # pedestal
    pw = h * 0.42
    cv.rect(x - pw / 2, y - h * 0.22, x + pw / 2, y, mix(base, lo, 0.3), 0.98)
    cv.rect(x - pw * 0.62, y - h * 0.25, x + pw * 0.62, y - h * 0.22, hi, 0.98)
    cv.rect(x - pw * 0.62, y - h * 0.03, x + pw * 0.62, y, mix(base, lo, 0.2), 0.98)
    # figure (classical standing silhouette)
    fy = y - h * 0.25
    lx = ctx.light_pos[0]
    col_l, col_r = (hi, lo) if lx < x else (lo, hi)
    # legs/robe
    cv.polygon([(x - h * 0.11, fy), (x - h * 0.06, fy - h * 0.32), (x + h * 0.06, fy - h * 0.32), (x + h * 0.11, fy)], mix(hi, lo, 0.5), 0.98)
    # torso
    cv.polygon([(x - h * 0.12, fy - h * 0.30), (x - h * 0.13, fy - h * 0.50), (x + h * 0.13, fy - h * 0.50), (x + h * 0.12, fy - h * 0.30)], mix(hi, lo, 0.55), 0.98)
    # arm raised
    cv.polyline([(x + h * 0.10, fy - h * 0.46), (x + h * 0.20, fy - h * 0.55), (x + h * 0.24, fy - h * 0.66)], mix(hi, lo, 0.5), h * 0.05)
    cv.polyline([(x - h * 0.10, fy - h * 0.46), (x - h * 0.17, fy - h * 0.34)], mix(hi, lo, 0.5), h * 0.05)
    # head
    cv.circle(x, fy - h * 0.58, h * 0.065, mix(hi, lo, 0.6), 0.98)
    # highlight
    cv.polygon([(x - h * 0.11, fy - h * 0.32), (x - h * 0.10, fy - h * 0.5), (x - h * 0.02, fy - h * 0.5), (x - h * 0.04, fy - h * 0.32)], col_l, 0.25, feather=1.0)


def draw_fountain(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv, pal = ctx.canvas, ctx.palette
    base = _stone(obj.color if (obj is not None and obj.color is not None) else (0.78, 0.76, 0.72), ctx, 0.25)
    hi, lo = light_gradient(base, pal, 0.25)
    _contact_shadow(cv, ctx, x, y, h * 0.75, h * 0.08, 0.4)
    # basin
    cv.ellipse(x, y - h * 0.08, h * 0.72 * cv.h / cv.w, h * 0.16, mix(base, lo, 0.2), 0.98)
    cv.ellipse(x, y - h * 0.11, h * 0.62 * cv.h / cv.w, h * 0.11, pal.water, 0.95)
    cv.ellipse(x, y - h * 0.12, h * 0.55 * cv.h / cv.w, h * 0.08, mix(pal.water, pal.water_highlight, 0.5), 0.6, mode="screen")
    # column
    cv.rect(x - h * 0.06, y - h * 0.55, x + h * 0.06, y - h * 0.12, mix(base, hi, 0.2), 0.98)
    cv.ellipse(x, y - h * 0.56, h * 0.26 * cv.h / cv.w, h * 0.07, hi, 0.98)
    cv.ellipse(x, y - h * 0.58, h * 0.2 * cv.h / cv.w, h * 0.04, pal.water, 0.9)
    # water jets
    for k in range(5):
        ang = -np.pi * 0.5 + (k - 2) * 0.32
        ln = h * rng.uniform(0.18, 0.3)
        ex, ey = x + np.cos(ang) * ln, y - h * 0.6 + np.sin(ang) * ln * 0.6 + h * 0.18
        pts = [(x, y - h * 0.6), ((x + ex) / 2, y - h * 0.6 - ln * 0.35), (ex, ey)]
        cv.polyline(pts, mix(pal.water_highlight, (1, 1, 1), 0.4), h * 0.016, opacity=0.75)
        cv.circle(ex, ey, h * 0.018, (1, 1, 1), 0.5)


def draw_gate(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv, pal = ctx.canvas, ctx.palette
    base = _stone(obj.color if (obj is not None and obj.color is not None) else (0.62, 0.60, 0.58), ctx, 0.3)
    hi, lo = light_gradient(base, pal, 0.22)
    _contact_shadow(cv, ctx, x, y, h * 0.8, h * 0.05, 0.4)
    W = h * 1.1
    pw = W * 0.18
    for side in (-1, 1):
        px = x + side * W * 0.42
        _wall(cv, ctx, px - pw / 2, px + pw / 2, y - h * 0.78, y, mix(base, hi if side * (1 if ctx.light_pos[0] > x else -1) > 0 else lo, 0.15))
        cv.rect(px - pw * 0.66, y - h * 0.83, px + pw * 0.66, y - h * 0.78, hi, 0.98)
        cv.rect(px - pw * 0.62, y - h * 0.04, px + pw * 0.62, y, mix(base, lo, 0.2), 0.98)
    # arch
    pts = []
    for k in range(17):
        ang = np.pi + k * np.pi / 16
        pts.append((x + np.cos(ang) * W * 0.34, y - h * 0.52 + np.sin(ang) * h * 0.32))
    cv.polyline(pts, hi, h * 0.09, opacity=0.98)
    cv.polyline([(p[0], p[1] + h * 0.05) for p in pts], lo, h * 0.03, opacity=0.5)


def draw_wall(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv, pal = ctx.canvas, ctx.palette
    base = _stone(obj.color if (obj is not None and obj.color is not None) else (0.60, 0.58, 0.56), ctx, 0.3)
    hi, lo = light_gradient(base, pal, 0.22)
    W = h * 3.0
    _wall(cv, ctx, x - W / 2, x + W / 2, y - h * 0.62, y, base)
    _battlements(cv, x - W / 2, x + W / 2, y - h * 0.62, h * 0.08, hi, merlons=15)
    for i in range(5):
        yy = y - h * 0.62 + h * 0.62 * (i + 0.5) / 5
        cv.line(x - W / 2, yy, x + W / 2, yy, mix(base, pal.shadow, 0.5), h * 0.008, opacity=0.3)
    # crenellation shadow line
    cv.line(x - W / 2, y - h * 0.62 + h * 0.08, x + W / 2, y - h * 0.62 + h * 0.08, lo, h * 0.012, opacity=0.5)
