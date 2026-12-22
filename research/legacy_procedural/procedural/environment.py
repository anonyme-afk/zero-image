"""Environment generators: sky, sun/moon, stars, clouds, aurora, mountains, hills, water,
beach, ground, forest background, desert, skyline, space, interior, cave, underwater,
studio and plain backdrops."""

from __future__ import annotations

import cv2
import numpy as np

from zero_image.procedural.noise import fbm, fbm_1d, value_noise_2d
from zero_image.procedural.util import (
    RenderContext,
    clamp,
    ellipse_mask,
    glow,
    mask_gradient,
    poly_mask,
    radial_mask,
    soft_shadow,
)
from zero_image.rendering.color import RGB, adjust_hsv, clamp01, mix, saturate, shade


def _region_mask(cv, y0: float, y1: float = 1.0, feather_px: float = 1.0) -> np.ndarray:
    yy = np.linspace(0.0, 1.0, cv.h, dtype=np.float32)[:, None]
    m = np.clip((yy - y0) * cv.h / max(feather_px, 1e-3) + 0.5, 0.0, 1.0) * np.clip(
        (y1 - yy) * cv.h / max(feather_px, 1e-3) + 0.5, 0.0, 1.0
    )
    return np.broadcast_to(m, (cv.h, cv.w)).astype(np.float32).copy()


# --------------------------------------------------------------------------- sky
def draw_sky(ctx: RenderContext, horizon: float | None = None, stops: list[RGB] | None = None) -> None:
    cv, pal = ctx.canvas, ctx.palette
    hz = ctx.horizon if horizon is None else horizon
    if stops is None:
        stops = [pal.sky_top, pal.sky_mid, pal.sky_horizon]
    cv.gradient(stops, "vertical", bounds=(0.0, 0.0, 1.0, hz))
    # continue below horizon with horizon colour so gaps never show black
    cv.gradient([pal.sky_horizon, mix(pal.sky_horizon, pal.fog, 0.5)], "vertical", bounds=(0.0, hz, 1.0, 1.0))


def draw_sun(ctx: RenderContext, x: float, y: float, radius: float = 0.07, glow_radius: float = 0.5,
             rays: bool = False, intensity: float = 1.0) -> None:
    cv, pal = ctx.canvas, ctx.palette
    glow(cv, x, y, glow_radius, pal.sun_glow, 0.55 * intensity, "screen", power=2.4)
    glow(cv, x, y, glow_radius * 0.45, pal.sun_glow, 0.6 * intensity, "screen", power=2.0)
    if rays:
        draw_light_rays(ctx, x, y, intensity=0.35 * intensity)
    cv.ellipse(x, y, radius * cv.h / cv.w, radius, pal.sun, opacity=0.95, mode="screen", feather=radius * cv.h * 0.08)
    glow(cv, x, y, radius * 2.2, (1.0, 0.98, 0.9), 0.5 * intensity, "screen", power=1.6)


def draw_light_rays(ctx: RenderContext, x: float, y: float, intensity: float = 0.3, count: int = 9) -> None:
    cv = ctx.canvas
    rng = ctx.sub_rng("rays")
    col = ctx.palette.sun_glow
    for i in range(count):
        ang = -np.pi * 0.5 + rng.uniform(-1.2, 1.2)
        spread = rng.uniform(0.02, 0.08)
        length = rng.uniform(0.5, 1.2)
        p1 = (x + np.cos(ang - spread) * length, y + np.sin(ang - spread) * length)
        p2 = (x + np.cos(ang + spread) * length, y + np.sin(ang + spread) * length)
        pts = [(x, y), p1, p2]
        m = poly_mask(cv, pts, feather=14.0)
        cv.paint_mask(m, col, intensity * rng.uniform(0.4, 1.0) * 0.4, "screen")


def draw_moon(ctx: RenderContext, x: float, y: float, radius: float = 0.055, crescent: bool = False) -> None:
    cv, pal = ctx.canvas, ctx.palette
    glow(cv, x, y, radius * 6.0, pal.sun_glow, 0.35, "screen", power=2.4)
    cv.ellipse(x, y, radius * cv.h / cv.w, radius, pal.sun, opacity=0.96, mode="screen", feather=1.0)
    # craters
    rng = ctx.sub_rng("moon")
    for _ in range(6):
        a = rng.uniform(0, 2 * np.pi)
        d = rng.uniform(0, radius * 0.6)
        cr = rng.uniform(0.12, 0.28) * radius
        cx = x + np.cos(a) * d * (cv.h / cv.w)
        cy = y + np.sin(a) * d
        cv.ellipse(cx, cy, cr * cv.h / cv.w, cr, shade(pal.sun, 0.82), opacity=0.35, feather=0.8)
    if crescent:
        cv.ellipse(x + radius * 0.55 * (cv.h / cv.w), y - radius * 0.15, radius * cv.h / cv.w * 0.95, radius * 0.95,
                   pal.sky_top, opacity=0.98, feather=1.2)


def draw_stars(ctx: RenderContext, horizon: float | None = None, count: int | None = None, milky_way: bool = False) -> None:
    cv = ctx.canvas
    hz = ctx.horizon if horizon is None else horizon
    rng = ctx.sub_rng("stars")
    if count is None:
        count = int(160 * ctx.detail + 120)
    for _ in range(count):
        x = rng.uniform(0, 1)
        y = rng.uniform(0, hz * 0.96) ** 1.0
        # fewer stars near horizon (haze)
        if rng.random() < (y / hz) * 0.7:
            continue
        b = rng.uniform(0.25, 1.0) ** 2
        r = rng.uniform(0.0012, 0.0038) * (0.6 + b)
        col = mix((0.8, 0.86, 1.0), (1.0, 0.95, 0.85), rng.uniform(0, 1))
        cv.ellipse(x, y, r * cv.h / cv.w, r, col, opacity=0.35 + 0.65 * b, mode="screen", feather=0.35)
        if b > 0.82 and rng.random() < 0.25:
            glow(cv, x, y, r * 5, col, 0.35, "screen", power=2.0)
    if milky_way:
        yy, xx = np.mgrid[0:cv.h, 0:cv.w].astype(np.float32)
        band = np.exp(-(((yy / cv.h - 0.35 * xx / cv.w - 0.12) * 3.2) ** 2))
        n = fbm(rng, cv.h, cv.w, octaves=5, base=(3, 6), persistence=0.55)
        m = np.clip(band * (0.35 + n * 0.9), 0, 1) * (yy / cv.h < hz)
        cv.paint_mask(m.astype(np.float32), mix(ctx.palette.accent, (0.65, 0.72, 1.0), 0.6), 0.35, "screen")


def draw_clouds(ctx: RenderContext, horizon: float | None = None, coverage: float = 0.5, stormy: bool = False,
                layers: int = 2) -> None:
    cv, pal = ctx.canvas, ctx.palette
    hz = ctx.horizon if horizon is None else horizon
    rng = ctx.sub_rng("clouds")
    yy, xx = np.mgrid[0:cv.h, 0:cv.w].astype(np.float32)
    yn = yy / cv.h
    for li in range(layers):
        scale = 1.0 - 0.35 * li
        base = (3.0 + 2.0 * li, 2.5 + 1.5 * li)
        n = fbm(rng, cv.h, cv.w, octaves=5, base=base, persistence=0.55, billow=not stormy)
        # domain warp for billowy shapes
        wx = (value_noise_2d(rng, cv.h, cv.w, 4, 4) - 0.5) * 0.12
        wy = (value_noise_2d(rng, cv.h, cv.w, 4, 4) - 0.5) * 0.12
        n = cv2.remap(n, (xx / cv.w + wx) * cv.w, (yy / cv.h + wy) * cv.h, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        cov = coverage if li == 0 else coverage * 0.7
        thr = 1.0 - cov
        alpha = np.clip((n - thr) / 0.22, 0.0, 1.0)
        # fade toward horizon
        vfade = np.clip((hz - yn) / max(hz * 0.35, 1e-3), 0.0, 1.0)
        alpha = alpha * vfade
        if stormy:
            light_k = np.clip((n - thr) * 1.2, 0, 1) * 0.5
            c_light = pal.cloud_light
            c_dark = pal.cloud_dark
        else:
            light_k = np.clip((n - thr) / 0.5, 0, 1)
            c_light = pal.cloud_light
            c_dark = pal.cloud_dark
        c_dark_a = np.array(c_dark, np.float32)[None, None, :]
        c_light_a = np.array(c_light, np.float32)[None, None, :]
        col = c_dark_a * (1 - light_k[..., None]) + c_light_a * light_k[..., None]
        # warm sun-side tint
        sx, sy = ctx.light_pos
        sunward = np.exp(-(((xx / cv.w - sx) * 1.6) ** 2 + ((yy / cv.h - sy) * 2.0) ** 2))
        col = col * (1 - sunward[..., None] * 0.35) + np.array(pal.sun_glow, np.float32)[None, None, :] * sunward[..., None] * 0.35
        cv.paint_mask(alpha.astype(np.float32), col.astype(np.float32), 0.92 if li == 0 else 0.75, "normal")


def draw_aurora(ctx: RenderContext, horizon: float | None = None) -> None:
    cv = ctx.canvas
    hz = ctx.horizon if horizon is None else horizon
    rng = ctx.sub_rng("aurora")
    yy, xx = np.mgrid[0:cv.h, 0:cv.w].astype(np.float32)
    yn, xn = yy / cv.h, xx / cv.w
    for k, col in enumerate([(0.15, 0.95, 0.65), (0.25, 0.75, 0.95), (0.65, 0.35, 0.95)]):
        phase = rng.uniform(0, 6)
        curve = 0.22 + 0.06 * np.sin(xn * rng.uniform(3, 6) + phase) + 0.03 * np.sin(xn * 13 + phase * 2)
        band = np.exp(-(((yn - curve) / 0.11) ** 2))
        curtain = 0.55 + 0.45 * np.sin(xn * rng.uniform(30, 60) + yn * 20 + phase)
        n = value_noise_2d(rng, cv.h, cv.w, 3, 8)
        m = np.clip(band * curtain * (0.4 + n), 0, 1) * (yn < hz) * 0.6
        cv.paint_mask(m.astype(np.float32), col, 0.55, "screen")


# ------------------------------------------------------------------ mountains
def draw_ridge_layer(
    ctx: RenderContext,
    horizon: float,
    height: float,
    top_color: RGB,
    bottom_color: RGB,
    light_color: RGB | None = None,
    snow: float = 0.0,
    snow_color: RGB = (0.93, 0.96, 1.0),
    cells: int = 5,
    octaves: int = 6,
    sharpness: float = 1.0,
    alpha: float = 1.0,
    salt: int = 0,
    light_x: float | None = None,
) -> np.ndarray:
    """Draw one fractal mountain/hill ridge and return its profile (normalised heights)."""
    cv = ctx.canvas
    w, h = cv.w, cv.h
    rng = ctx.sub_rng("ridge", salt)
    n = fbm_1d(rng, w, octaves=octaves, base_cells=cells, persistence=0.52, ridged=True)
    n = (n - n.min()) / (n.max() - n.min() + 1e-6)
    profile = n ** sharpness
    y_norm = horizon - height * profile
    y_px = (y_norm * h).astype(np.float32)
    yy = np.arange(h, dtype=np.float32)[:, None]
    mask = np.clip(yy - y_px[None, :] + 0.5, 0.0, 1.0)
    depth_px = max(1.0, height * h * 1.15)
    t = np.clip((yy - y_px[None, :]) / depth_px, 0.0, 1.0)
    ctop = np.array(top_color, np.float32)[None, None, :]
    cbot = np.array(bottom_color, np.float32)[None, None, :]
    col = ctop * (1 - t[..., None]) + cbot * t[..., None]
    slope = np.gradient(y_px)
    lx = ctx.light_pos[0] if light_x is None else light_x
    sign = 1.0 if lx >= 0.5 else -1.0
    lit = np.clip(slope * sign / max(1.0, h * 0.012), -1.0, 1.0)
    col = col * (1.0 + 0.30 * lit[None, :, None])
    if light_color is not None:
        lc = np.array(light_color, np.float32)[None, None, :]
        k = (np.clip(lit, 0, 1) * 0.18)[None, :, None]
        col = col * (1 - k) + lc * k
    if snow > 0:
        thr = 1.0 - snow * 0.6
        edge = fbm_1d(rng, w, octaves=4, base_cells=28, persistence=0.5)
        sm = np.clip((profile + (edge - 0.5) * 0.12 - thr) / 0.07, 0.0, 1.0)
        near_top = np.clip(1.0 - t * 3.2, 0.0, 1.0)
        k = (sm[None, :] * near_top)[..., None]
        scol = np.array(snow_color, np.float32)[None, None, :]
        col = col * (1 - k) + scol * k * (0.9 + 0.1 * np.clip(lit, 0, 1)[None, :, None])
    col = np.clip(col, 0.0, 1.0).astype(np.float32)
    cv.paint_mask((mask * alpha).astype(np.float32), col, 1.0, "normal")
    return profile


def draw_mountains(ctx: RenderContext, horizon: float | None = None, layers: int = 3, snow: float = 0.55) -> None:
    cv, pal = ctx.canvas, ctx.palette
    hz = ctx.horizon if horizon is None else horizon
    env = ctx.spec.environment
    snowy = env == "snow" or ctx.spec.weather == "snow"
    snow = max(snow, 0.85) if snowy else snow
    if env in ("desert", "canyon"):
        snow = 0.0
    if layers >= 1:
        draw_ridge_layer(
            ctx, hz, 0.30, mix(pal.mountain_far, pal.fog, 0.45), pal.fog, pal.sun,
            snow=snow * 0.9, cells=4, octaves=6, salt=1,
        )
    if layers >= 2:
        draw_ridge_layer(
            ctx, hz, 0.24, pal.mountain_far, mix(pal.mountain_far, pal.fog, 0.35), pal.sun,
            snow=snow * 0.75, cells=5, octaves=6, salt=2,
        )
    if layers >= 3:
        draw_ridge_layer(
            ctx, hz, 0.17, pal.mountain_mid, mix(pal.mountain_near, pal.fog, 0.25), pal.sun,
            snow=snow * 0.55, cells=6, octaves=6, salt=3,
        )
    if layers >= 4:
        draw_ridge_layer(
            ctx, hz, 0.10, pal.mountain_near, mix(pal.mountain_near, pal.ground_top, 0.35), pal.sun,
            snow=snow * 0.3, cells=7, octaves=5, salt=4,
        )


def draw_hills(ctx: RenderContext, horizon: float | None = None, layers: int = 3, snow: float = 0.0) -> None:
    cv, pal = ctx.canvas, ctx.palette
    hz = ctx.horizon if horizon is None else horizon
    snowy = ctx.spec.environment == "snow" or ctx.spec.weather == "snow"
    specs = [
        (0.16, mix(pal.ground_top, pal.fog, 0.5), mix(pal.ground_top, pal.fog, 0.3), 3, 5),
        (0.12, mix(pal.ground_top, pal.fog, 0.2), pal.ground_top, 4, 5),
        (0.09, pal.ground_top, mix(pal.ground_top, pal.ground_bottom, 0.5), 5, 5),
    ][: max(1, layers)]
    for i, (hgt, ctop, cbot, cells, octs) in enumerate(specs):
        if snowy:
            ctop = mix(ctop, (0.92, 0.95, 0.98), 0.75)
            cbot = mix(cbot, (0.8, 0.86, 0.94), 0.65)
        draw_ridge_layer(ctx, hz, hgt, ctop, cbot, pal.sun, snow=(0.9 if snowy else snow), cells=cells, octaves=octs,
                         salt=10 + i)


# -------------------------------------------------------------------- ground
def draw_ground(ctx: RenderContext, horizon: float | None = None, kind: str | None = None,
                top_color: RGB | None = None, bottom_color: RGB | None = None) -> None:
    cv, pal = ctx.canvas, ctx.palette
    hz = ctx.horizon if horizon is None else horizon
    kind = kind or ctx.spec.environment
    rng = ctx.sub_rng("ground")
    c_top = top_color or mix(pal.ground_top, pal.fog, 0.15)
    c_bot = bottom_color or pal.ground_bottom
    if kind == "snow" or ctx.spec.weather == "snow":
        c_top = mix((0.88, 0.92, 0.97), pal.sky_horizon, 0.3)
        c_bot = mix((0.62, 0.70, 0.82), pal.shadow, 0.3)
    cv.gradient([c_top, mix(c_top, c_bot, 0.45), c_bot], "vertical", bounds=(0.0, hz, 1.0, 1.0))
    # texture
    y0 = int(hz * cv.h)
    rh = cv.h - y0
    if rh <= 2:
        return
    region = _region_mask(cv, hz, 1.0)
    if kind in ("meadow", "hills", "forest", "plain"):
        n = fbm(rng, rh, cv.w, octaves=4, base=(max(2, rh / 40.0), 6), persistence=0.55)
        n = cv2.resize(n, (cv.w, rh), interpolation=cv2.INTER_LINEAR)
        full = np.zeros((cv.h, cv.w), np.float32)
        full[y0:] = n
        lightm = np.clip((full - 0.5) * 1.6, -1, 1)
        col_hi = np.array(mix(c_top, pal.light, 0.25), np.float32)[None, None, :]
        col_lo = np.array(mix(c_bot, pal.shadow, 0.3), np.float32)[None, None, :]
        k = np.clip(lightm, 0, 1)[..., None] * 0.25
        col = np.array(c_top, np.float32)[None, None, :] * (1 - k) + col_hi * k
        k2 = np.clip(-lightm, 0, 1)[..., None] * 0.25
        col = col * (1 - k2) + col_lo * k2
        cv.paint_mask(region * 0.85, col.astype(np.float32), 0.6, "normal")
        if kind in ("meadow", "hills") and ctx.detail >= 0.8:
            _grass_detail(ctx, hz)
            _meadow_flowers(ctx, hz)
    elif kind in ("desert",):
        n = fbm(rng, rh, cv.w, octaves=4, base=(max(2, rh / 50.0), 3), persistence=0.5)
        n = cv2.resize(n, (cv.w, rh), interpolation=cv2.INTER_LINEAR)
        full = np.zeros((cv.h, cv.w), np.float32)
        full[y0:] = n
        k = np.clip((full - 0.45) * 1.5, 0, 1)[..., None] * 0.4
        col = np.array(c_top, np.float32)[None, None, :] * (1 - k) + np.array(mix(c_top, pal.light, 0.4), np.float32)[None, None, :] * k
        cv.paint_mask(region, col.astype(np.float32), 0.8, "normal")
    elif kind == "snow":
        n = fbm(rng, rh, cv.w, octaves=4, base=(max(2, rh / 60.0), 4), persistence=0.5)
        full = np.zeros((cv.h, cv.w), np.float32)
        full[y0:] = cv2.resize(n, (cv.w, rh), interpolation=cv2.INTER_LINEAR)
        k = np.clip((full - 0.5) * 2, 0, 1)[..., None] * 0.2
        col = np.array(c_top, np.float32)[None, None, :] * (1 - k) + np.array(mix(c_top, (1, 1, 1), 0.5), np.float32)[None, None, :] * k
        cv.paint_mask(region, col.astype(np.float32), 0.8, "normal")
    elif kind in ("rock", "cave", "canyon"):
        n = fbm(rng, rh, cv.w, octaves=5, base=(max(2, rh / 30.0), 5), persistence=0.55)
        full = np.zeros((cv.h, cv.w), np.float32)
        full[y0:] = cv2.resize(n, (cv.w, rh), interpolation=cv2.INTER_LINEAR)
        k = np.clip((full - 0.5) * 2, -1, 1)[..., None]
        col = np.array(c_top, np.float32)[None, None, :] * (1 + 0.25 * k)
        cv.paint_mask(region, np.clip(col, 0, 1).astype(np.float32), 0.7, "normal")


def _grass_detail(ctx: RenderContext, hz: float) -> None:
    cv = ctx.canvas
    rng = ctx.sub_rng("grass")
    pal = ctx.palette
    n = int(140 * ctx.detail * (cv.w / 512.0))
    for _ in range(n):
        depth = rng.random() ** 0.7  # 0 near horizon, 1 bottom
        y = hz + depth * (1.0 - hz)
        x = rng.uniform(0, 1)
        hgt = (0.006 + 0.018 * depth) * rng.uniform(0.6, 1.4)
        col = mix(pal.ground_top, pal.ground_bottom, depth * rng.uniform(0.5, 1.0))
        col = mix(col, pal.light, rng.uniform(0.0, 0.25))
        cv.line(x, y, x + rng.uniform(-0.004, 0.004), y - hgt, col, max(0.0012, 0.0025 * depth), opacity=0.55)


def _meadow_flowers(ctx: RenderContext, hz: float) -> None:
    cv = ctx.canvas
    rng = ctx.sub_rng("flowers")
    pal = ctx.palette
    n = int(50 * ctx.detail * (cv.w / 512.0))
    for _ in range(n):
        depth = rng.random() ** 0.6
        y = hz + depth * (1.0 - hz)
        x = rng.uniform(0, 1)
        r = (0.002 + 0.004 * depth) * rng.uniform(0.7, 1.3)
        col = rng.choice([pal.accent, pal.accent2, (1, 0.95, 0.9), (1.0, 0.8, 0.3)]) if rng.random() < 0.7 else mix(pal.accent, pal.ground_top, 0.5)
        col = mix(tuple(float(c) for c in col), pal.ground_top, 0.25 * (1 - depth))
        cv.ellipse(x, y, r * cv.h / cv.w, r, col, opacity=0.8, feather=0.5)


def draw_road(ctx: RenderContext, horizon: float | None = None) -> None:
    """Perspective road trapezoid with lane markings (for vehicle scenes)."""
    cv, pal = ctx.canvas, ctx.palette
    hz = ctx.horizon if horizon is None else horizon
    road_col = mix((0.22, 0.22, 0.25), pal.shadow, 0.35)
    pts = [(0.5 - 0.04, hz), (0.5 + 0.04, hz), (1.25, 1.02), (-0.25, 1.02)]
    m = poly_mask(cv, pts, feather=1.0)
    mask_gradient(cv, m, mix(road_col, pal.fog, 0.35), road_col, 0.95)
    # centre dashed line
    for i in range(6):
        t0 = (i + 0.15) / 6.0
        t1 = (i + 0.6) / 6.0
        y0 = hz + (1.02 - hz) * (t0 ** 1.8)
        y1 = hz + (1.02 - hz) * (t1 ** 1.8)
        w0 = 0.004 + 0.02 * t0
        w1 = 0.004 + 0.02 * t1
        cv.polygon([(0.5 - w0, y0), (0.5 + w0, y0), (0.5 + w1, y1), (0.5 - w1, y1)], (0.85, 0.82, 0.72), 0.7, feather=0.8)
    # road edges
    cv.polyline([(0.5 - 0.04, hz), (-0.25, 1.02)], (0.8, 0.8, 0.78), 0.004, opacity=0.5)
    cv.polyline([(0.5 + 0.04, hz), (1.25, 1.02)], (0.8, 0.8, 0.78), 0.004, opacity=0.5)


# --------------------------------------------------------------------- water
def draw_water(ctx: RenderContext, horizon: float | None = None, sun_x: float | None = None,
               reflection: float = 0.7, wave_strength: float = 1.0, top: float | None = None) -> None:
    cv, pal = ctx.canvas, ctx.palette
    hz = ctx.horizon if horizon is None else horizon
    rng = ctx.sub_rng("water")
    c_top = mix(pal.water, pal.sky_horizon, 0.4)
    c_bot = pal.water_deep
    cv.gradient([c_top, pal.water, c_bot], "vertical", bounds=(0.0, hz, 1.0, 1.0))
    y0 = int(hz * cv.h)
    rh = cv.h - y0
    if rh <= 2:
        return
    region = _region_mask(cv, hz, 1.0)
    # horizontal wave streaks
    n = fbm(rng, rh, cv.w, octaves=4, base=(max(3, rh / 10.0), 3), persistence=0.55)
    n = cv2.resize(n, (cv.w, rh), interpolation=cv2.INTER_LINEAR)
    full = np.zeros((cv.h, cv.w), np.float32)
    full[y0:] = n
    waves = np.clip((full - 0.5) * 2.4, -1, 1)
    # near-horizon calm, foreground more textured
    yy = np.linspace(0, 1, cv.h, dtype=np.float32)[:, None]
    persp = np.clip((yy - hz) / max(1e-3, 1 - hz), 0, 1)
    hi_mask = np.clip(waves, 0, 1) * (0.35 + 0.65 * persp) * wave_strength
    lo_mask = np.clip(-waves, 0, 1) * (0.25 + 0.5 * persp) * wave_strength
    cv.paint_mask((hi_mask * region).astype(np.float32), mix(pal.water, pal.water_highlight, 0.55), 0.45, "screen")
    cv.paint_mask((lo_mask * region).astype(np.float32), pal.water_deep, 0.35, "normal")
    # sun / moon reflection column
    sx = ctx.light_pos[0] if sun_x is None else sun_x
    if reflection > 0:
        xx = np.linspace(0, 1, cv.w, dtype=np.float32)[None, :]
        width = 0.015 + 0.16 * persp ** 1.2
        band = np.exp(-(((xx - sx) / width) ** 2))
        shimmer = 0.55 + 0.45 * np.clip(waves, -1, 1)
        col = mix(pal.water_highlight, pal.sun, 0.55)
        m = (band * shimmer * (0.4 + 0.6 * persp) * region * reflection).astype(np.float32)
        cv.paint_mask(m, col, 0.75, "screen")
        # bright core streak near horizon
        core = np.exp(-(((xx - sx) / 0.035) ** 2)) * region * np.clip(1.2 - persp * 2.5, 0, 1)
        cv.paint_mask(core.astype(np.float32), pal.sun, 0.55 * reflection, "screen")


def draw_beach(ctx: RenderContext, horizon: float | None = None) -> None:
    cv, pal = ctx.canvas, ctx.palette
    hz = ctx.horizon if horizon is None else horizon
    sea_hz = hz - 0.02
    ctx.horizon = hz
    draw_water(ctx, horizon=sea_hz, reflection=0.6)
    # sand from ~0.72
    sand_y = min(0.86, hz + (1 - hz) * 0.45)
    pts = [(-0.05, sand_y + 0.015), (0.25, sand_y - 0.01), (0.6, sand_y + 0.005), (1.05, sand_y - 0.02), (1.05, 1.02), (-0.05, 1.02)]
    m = poly_mask(cv, pts, feather=2.0)
    sand_top = mix((0.86, 0.76, 0.56), pal.sky_horizon, 0.25)
    sand_bot = mix((0.62, 0.50, 0.34), pal.shadow, 0.35)
    mask_gradient(cv, m, sand_top, sand_bot, 0.98)
    # foam line
    cv.polyline(pts[:4], (0.96, 0.97, 0.98), 0.008, opacity=0.65, feather=1.5)
    # wet sand sheen
    wet = poly_mask(cv, [(pts[0][0], sand_y + 0.015), (pts[1][0], sand_y - 0.01), (pts[2][0], sand_y + 0.005), (pts[3][0], sand_y - 0.02),
                         (1.05, sand_y + 0.05), (-0.05, sand_y + 0.06)], feather=3.0)
    cv.paint_mask(wet, pal.water_highlight, 0.18, "screen")


# ---------------------------------------------------------- forest background
def draw_forest_background(ctx: RenderContext, horizon: float | None = None, layers: int = 3) -> None:
    cv, pal = ctx.canvas, ctx.palette
    hz = ctx.horizon if horizon is None else horizon
    rng = ctx.sub_rng("forest_bg")
    for li in range(layers - 1, -1, -1):
        depth = 0.3 + 0.28 * li
        base = ctx.atmos(mix(pal.ground_top, pal.mountain_near, 0.5), depth)
        dark = ctx.atmos(shade(pal.ground_top, 0.55), depth * 0.9)
        hgt_base = 0.10 + 0.05 * li
        x = -0.02
        while x < 1.02:
            w = rng.uniform(0.025, 0.055) * (0.7 + 0.5 * li)
            hgt = hgt_base * rng.uniform(0.75, 1.35)
            top = hz - hgt
            # conifer silhouette (3 stacked triangles)
            col = mix(base, dark, rng.uniform(0.2, 0.7))
            for k in range(3):
                yb = hz - hgt * 0.15 * k
                yt = top + hgt * 0.28 * k
                ww = w * (1.0 - 0.22 * k)
                cv.polygon([(x + w / 2, yt), (x + w / 2 + ww / 2, yb), (x + w / 2 - ww / 2, yb)], col, 0.95, feather=0.9)
            cv.rect(x + w / 2 - w * 0.05, hz - hgt * 0.12, x + w / 2 + w * 0.05, hz + 0.01, mix(col, pal.shadow, 0.4), 0.9, feather=0.7)
            x += w * rng.uniform(0.55, 0.9)
    # mist at the tree base
    yy = np.linspace(0, 1, cv.h, dtype=np.float32)[:, None]
    mist = np.exp(-(((yy - hz) / 0.06) ** 2)) * np.ones((1, cv.w), np.float32)
    cv.paint_mask(mist.astype(np.float32), pal.fog, 0.28, "screen")


# --------------------------------------------------------------- city skyline
def draw_skyline(ctx: RenderContext, horizon: float | None = None, layers: int = 3, neon: bool = False,
                 lit_prob: float | None = None) -> None:
    cv, pal = ctx.canvas, ctx.palette
    hz = ctx.horizon if horizon is None else horizon
    rng = ctx.sub_rng("skyline")
    night = pal.darkness > 0.45
    if lit_prob is None:
        lit_prob = 0.38 if night else 0.06
    for li in range(layers - 1, -1, -1):
        depth = 0.32 + 0.26 * li
        base_col = mix(pal.mountain_near, pal.mountain_mid, 0.4)
        base_col = ctx.atmos(base_col, depth)
        top_col = mix(base_col, pal.sky_horizon, 0.35)
        x = -0.02
        layer_scale = 0.72 + 0.22 * li
        while x < 1.02:
            bw = rng.uniform(0.035, 0.085) * layer_scale
            bh = rng.uniform(0.10, 0.34) * layer_scale * (1.0 if rng.random() > 0.12 else 1.6)
            bh = min(bh, 0.52)
            top = hz - bh
            col = mix(base_col, top_col, rng.uniform(0.2, 0.9))
            m = poly_mask(cv, [(x, top), (x + bw, top), (x + bw, hz + 0.02), (x, hz + 0.02)], feather=0.8)
            mask_gradient(cv, m, col, base_col, 0.97, bounds=(0.0, top, 1.0, hz + 0.02))
            # roof variations
            rv = rng.random()
            if rv < 0.18:
                # antenna
                cv.line(x + bw * 0.5, top, x + bw * 0.5, top - bh * 0.22, col, 0.0025, 0.9)
                if night:
                    cv.circle(x + bw * 0.5, top - bh * 0.22, 0.004, (1.0, 0.3, 0.25), opacity=0.9, mode="screen")
            elif rv < 0.36:
                # stepped top
                cv.rect(x + bw * 0.2, top - bh * 0.08, x + bw * 0.8, top + 0.002, col, 0.95)
            elif rv < 0.48:
                # spire
                cv.polygon([(x + bw * 0.5, top - bh * 0.2), (x + bw * 0.72, top + 0.002), (x + bw * 0.28, top + 0.002)], col, 0.95)
            # windows
            cols = max(1, int(bw / 0.011))
            rows = max(1, int(bh / 0.016))
            ww = bw / cols * 0.5
            wh = bh / rows * 0.5
            for r in range(rows):
                for c in range(cols):
                    if rng.random() > (0.8 if night else 0.55):
                        continue
                    wx = x + (c + 0.25) * bw / cols
                    wy = top + (r + 0.25) * bh / rows
                    if night:
                        if rng.random() < lit_prob:
                            if neon and rng.random() < 0.3:
                                wc = rng.choice([pal.accent, pal.accent2, (1.0, 0.9, 0.6)])
                            else:
                                wc = mix((1.0, 0.86, 0.55), (1.0, 0.72, 0.35), rng.random())
                            cv.rect(wx, wy, wx + ww, wy + wh, wc, opacity=rng.uniform(0.65, 0.95), mode="screen", feather=0.3)
                    else:
                        wc = mix(col, pal.sky_horizon, rng.uniform(0.25, 0.6))
                        cv.rect(wx, wy, wx + ww, wy + wh, wc, opacity=0.55, feather=0.3)
            x += bw + rng.uniform(0.002, 0.012)
    # haze glow at the horizon
    glow_m = np.exp(-(((np.linspace(0, 1, cv.h, dtype=np.float32)[:, None] - hz) / 0.05) ** 2)) * np.ones((1, cv.w), np.float32)
    cv.paint_mask(glow_m.astype(np.float32), pal.fog, 0.22, "screen")


# --------------------------------------------------------------------- space
def draw_space(ctx: RenderContext) -> None:
    cv, pal = ctx.canvas, ctx.palette
    rng = ctx.sub_rng("space")
    cv.gradient([pal.sky_top, pal.sky_mid, pal.sky_horizon], "vertical")
    h, w = cv.h, cv.w
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # nebula: domain-warped fbm
    n1 = fbm(rng, h, w, octaves=5, base=(3, 4), persistence=0.55)
    n2 = fbm(rng, h, w, octaves=4, base=(4, 5), persistence=0.5)
    wx = (n2 - 0.5) * w * 0.08
    wy = (n1 - 0.5) * h * 0.08
    neb = cv2.remap(n1, xx + wx, yy + wy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    m1 = np.clip((neb - 0.45) * 2.2, 0, 1)
    n3 = fbm(rng, h, w, octaves=4, base=(2, 3), persistence=0.6)
    n3 = cv2.remap(n3, xx - wy * 1.3, yy + wx * 1.3, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    m2 = np.clip((n3 - 0.5) * 2.4, 0, 1)
    cv.paint_mask(m1.astype(np.float32), mix(pal.accent, (0.45, 0.25, 0.85), 0.5), 0.5, "screen")
    cv.paint_mask(m2.astype(np.float32), mix(pal.accent2, (0.2, 0.5, 0.95), 0.5), 0.45, "screen")
    draw_stars(ctx, horizon=1.0, count=int(260 * ctx.detail + 180), milky_way=True)


# ------------------------------------------------------------------ interior
def draw_interior(ctx: RenderContext) -> None:
    cv, pal = ctx.canvas, ctx.palette
    rng = ctx.sub_rng("interior")
    hz = ctx.horizon
    night = pal.darkness > 0.5
    wall_top = mix(pal.mountain_far, (0.30, 0.26, 0.22), 0.6)
    wall_bot = mix(pal.mountain_near, (0.22, 0.18, 0.15), 0.6)
    # back wall
    cv.gradient([wall_top, wall_bot], "vertical", bounds=(0.12, 0.08, 0.88, hz))
    cv.gradient([mix(wall_top, pal.shadow, 0.4), mix(wall_bot, pal.shadow, 0.45)], "vertical", bounds=(0.0, 0.0, 0.12, 1.0))
    cv.gradient([mix(wall_top, pal.shadow, 0.45), mix(wall_bot, pal.shadow, 0.5)], "vertical", bounds=(0.88, 0.0, 1.0, 1.0))
    cv.rect(0.0, 0.0, 1.0, 0.08, mix(pal.shadow, wall_top, 0.3), 0.95)
    # floor
    floor_top = mix(pal.ground_top, (0.30, 0.22, 0.16), 0.7)
    floor_bot = mix(floor_top, pal.shadow, 0.5)
    cv.gradient([floor_top, floor_bot], "vertical", bounds=(0.0, hz, 1.0, 1.0))
    # perspective floor boards
    vx, vy = 0.5, hz - 0.15
    for i in range(-8, 9):
        xb = 0.5 + i * 0.12
        cv.line(vx, hz, xb, 1.0, mix(floor_top, pal.shadow, 0.35), 0.002, opacity=0.5)
    for i in range(4):
        t = (i + 1) / 5
        y = hz + (1 - hz) * (t ** 1.6)
        cv.line(0, y, 1, y, mix(floor_top, pal.shadow, 0.3), 0.0015, opacity=0.4)
    # window on back wall with light
    wx0, wy0, wx1, wy1 = 0.60, 0.20, 0.82, 0.52
    sky = [pal.sky_top, pal.sky_mid, pal.sky_horizon] if night else [pal.sky_mid, pal.sky_horizon, mix(pal.sky_horizon, (1, 1, 1), 0.3)]
    m = poly_mask(cv, [(wx0, wy0), (wx1, wy0), (wx1, wy1), (wx0, wy1)], feather=1.0)
    arr = np.zeros((cv.h, cv.w, 3), np.float32)
    x0, x1 = int(wx0 * cv.w), int(wx1 * cv.w)
    y0, y1 = int(wy0 * cv.h), int(wy1 * cv.h)
    from zero_image.rendering.color import gradient_ramp

    ramp = gradient_ramp(sky, max(2, y1 - y0))[:, None, :]
    arr[y0:y1, x0:x1] = ramp
    arr[:y0] = sky[0]
    arr[y1:] = sky[-1]
    arr[:, :x0] = sky[0]
    arr[:, x1:] = sky[-1]
    cv.paint_mask(m, arr, 0.98)
    cv.polyline([(wx0, wy0), (wx1, wy0), (wx1, wy1), (wx0, wy1)], mix(pal.shadow, (0.2, 0.15, 0.1), 0.5), 0.008, closed=True)
    cv.line((wx0 + wx1) / 2, wy0, (wx0 + wx1) / 2, wy1, mix(pal.shadow, (0.2, 0.15, 0.1), 0.5), 0.005)
    cv.line(wx0, (wy0 + wy1) / 2, wx1, (wy0 + wy1) / 2, mix(pal.shadow, (0.2, 0.15, 0.1), 0.5), 0.005)
    # light shaft
    beam = poly_mask(cv, [(wx0, wy0), (wx1, wy0), (wx1 + 0.18, 0.98), (wx0 - 0.05, 0.98)], feather=18.0)
    cv.paint_mask(beam * 0.5, pal.sun if not night else pal.sun_glow, 0.22, "screen")
    glow(cv, (wx0 + wx1) / 2, (wy0 + wy1) / 2, 0.35, pal.sun_glow, 0.25, "screen")


def draw_cave(ctx: RenderContext) -> None:
    cv, pal = ctx.canvas, ctx.palette
    rng = ctx.sub_rng("cave")
    hz = ctx.horizon
    cv.gradient([mix(pal.mountain_near, (0.05, 0.04, 0.04), 0.5), pal.shadow], "vertical")
    # opening in the middle
    ox, oy, orx, ory = 0.52, 0.46, 0.20, 0.24
    m = ellipse_mask(cv, ox, oy, orx, ory, feather=10.0)
    out_col = [pal.sky_top, pal.sky_mid, pal.sky_horizon]
    from zero_image.rendering.color import gradient_ramp

    ramp = gradient_ramp(out_col, cv.h)[:, None, :]
    arr = np.broadcast_to(ramp, (cv.h, cv.w, 3)).astype(np.float32).copy()
    cv.paint_mask(m, arr, 0.95)
    glow(cv, ox, oy, 0.3, pal.sun_glow, 0.4, "screen")
    # cave walls (dark masses left/right/top)
    left = [(0, 0), (0.34, 0), (0.30, 0.2), (0.36, 0.42), (0.28, 0.62), (0.33, 0.8), (0.22, 1.0), (0, 1.0)]
    right = [(1, 0), (0.70, 0), (0.74, 0.22), (0.68, 0.45), (0.78, 0.66), (0.70, 0.85), (0.82, 1.0), (1, 1.0)]
    top = [(0, 0), (1, 0), (1, 0.10), (0.8, 0.14), (0.62, 0.08), (0.5, 0.16), (0.38, 0.09), (0.2, 0.15), (0, 0.10)]
    for pts in (left, right, top):
        mm = poly_mask(cv, pts, feather=4.0)
        col = mix(pal.mountain_near, (0.04, 0.035, 0.03), 0.6)
        mask_gradient(cv, mm, mix(col, pal.fog, 0.12), col, 0.97)
    # stalactites
    for _ in range(int(10 * ctx.detail) + 4):
        x = rng.uniform(0.15, 0.85)
        w = rng.uniform(0.02, 0.05)
        ln = rng.uniform(0.04, 0.14)
        cv.polygon([(x - w / 2, 0.0), (x + w / 2, 0.0), (x, ln)], mix(pal.mountain_near, (0.03, 0.03, 0.03), 0.6), 0.95)
    # floor
    floor = [(0.18, 1.0), (0.3, 0.74), (0.5, 0.70), (0.72, 0.75), (0.84, 1.0)]
    fm = poly_mask(cv, floor, feather=3.0)
    mask_gradient(cv, fm, mix(pal.ground_top, pal.fog, 0.3), mix(pal.ground_bottom, pal.shadow, 0.5), 0.95)
    # light beam
    beam = poly_mask(cv, [(ox - orx * 0.5, oy), (ox + orx * 0.5, oy), (ox + 0.28, 1.0), (ox - 0.3, 1.0)], feather=22.0)
    cv.paint_mask(beam * 0.5, pal.sun_glow, 0.18, "screen")


def draw_underwater(ctx: RenderContext) -> None:
    cv, pal = ctx.canvas, ctx.palette
    rng = ctx.sub_rng("underwater")
    top = (0.10, 0.42, 0.55)
    mid = (0.04, 0.20, 0.36)
    bot = (0.01, 0.06, 0.16)
    cv.gradient([top, mid, bot], "vertical")
    # light shafts
    for _ in range(7):
        x = rng.uniform(0.05, 0.95)
        w = rng.uniform(0.03, 0.09)
        m = poly_mask(cv, [(x, 0), (x + w, 0), (x + w * 2.4 + 0.1, 1), (x + w * 1.2 + 0.1, 1)], feather=18.0)
        cv.paint_mask(m * 0.4, (0.5, 0.85, 0.95), 0.25, "screen")
    # seabed
    hz = ctx.horizon
    draw_ridge_layer(ctx, 0.98, 0.16, mix((0.30, 0.36, 0.30), pal.fog, 0.3), mix((0.10, 0.14, 0.16), pal.shadow, 0.4),
                     None, snow=0.0, cells=5, octaves=5, salt=77)
    # caustic sparkles
    n = fbm(rng, cv.h, cv.w, octaves=3, base=(5, 7), persistence=0.5)
    m = np.clip((n - 0.62) * 4.0, 0, 1) * 0.5
    cv.paint_mask(m.astype(np.float32), (0.6, 0.9, 1.0), 0.25, "screen")


# --------------------------------------------------------------- studio/plain
def draw_studio_backdrop(ctx: RenderContext) -> None:
    cv, pal = ctx.canvas, ctx.palette
    hz = ctx.horizon
    cv.gradient([pal.sky_top, pal.sky_mid, pal.sky_horizon], "vertical", bounds=(0.0, 0.0, 1.0, hz))
    floor_top = mix(pal.ground_top, pal.sky_horizon, 0.25)
    floor_bot = mix(pal.ground_bottom, pal.shadow, 0.3)
    cv.gradient([floor_top, floor_bot], "vertical", bounds=(0.0, hz, 1.0, 1.0))
    # cyclorama seam softening
    yy = np.linspace(0, 1, cv.h, dtype=np.float32)[:, None]
    seam = np.exp(-(((yy - hz) / 0.05) ** 2)) * np.ones((1, cv.w), np.float32)
    cv.paint_mask(seam.astype(np.float32), mix(floor_top, pal.light, 0.25), 0.4, "screen")
    # key light spot on backdrop
    glow(cv, 0.5, 0.38, 0.55, pal.sun_glow, 0.3, "screen", power=2.0)
    glow(cv, 0.5, hz + 0.05, 0.42, pal.light, 0.2, "screen", power=2.2)


def draw_plain_backdrop(ctx: RenderContext, portrait: bool = False) -> None:
    cv, pal = ctx.canvas, ctx.palette
    # rich gradient derived from palette
    if portrait:
        stops = [mix(pal.sky_top, pal.shadow, 0.3), pal.sky_mid, mix(pal.sky_horizon, pal.sky_mid, 0.4)]
    else:
        stops = [pal.sky_top, pal.sky_mid, pal.sky_horizon]
    cv.gradient(stops, "vertical")
    # soft studio light behind the subject
    glow(cv, 0.5, 0.42, 0.55, mix(pal.sky_horizon, pal.light, 0.4), 0.35, "screen", power=2.2)
    glow(cv, 0.18, 0.2, 0.3, pal.accent, 0.12, "screen", power=2.5)
    glow(cv, 0.85, 0.75, 0.35, pal.accent2, 0.12, "screen", power=2.5)
    # subtle haze texture
    rng = ctx.sub_rng("plain")
    n = fbm(rng, cv.h, cv.w, octaves=3, base=(3, 3), persistence=0.5)
    cv.paint_mask((n * 0.25).astype(np.float32), mix(pal.sky_mid, pal.sky_horizon, 0.5), 0.25, "softlight")
