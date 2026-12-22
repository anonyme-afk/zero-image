"""Parametric animal generators: quadrupeds, birds, marine life, insects, fantasy creatures.

Each animal is assembled from a small body plan (torso, head, ears, legs, tail, markings)
driven by the prompt's colour, attributes and pose.  Output is a stylised illustration.
"""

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
from zero_image.rendering.color import RGB, mix, shade


def _colors(ctx: RenderContext, obj, default: RGB) -> tuple[RGB, RGB, RGB]:
    """Return (light, base, dark) for the animal."""
    pal = ctx.palette
    base = obj.color if (obj is not None and obj.color is not None) else default
    light = mix(base, pal.light, 0.28)
    dark = mix(shade(base, 0.5), pal.shadow, 0.4)
    return light, base, dark


def _eye(cv, x, y, r, anime: bool = False):
    cv.circle(x, y, r, (0.06, 0.05, 0.05), 0.98, feather=0.4)
    cv.circle(x - r * 0.3 * cv.h / cv.w, y - r * 0.3, r * 0.35, (1, 1, 1), 0.95, mode="screen")
    if anime:
        cv.circle(x + r * 0.3 * cv.h / cv.w, y + r * 0.25, r * 0.22, (1, 1, 1), 0.7, mode="screen")


# ------------------------------------------------------------------ quadrupeds
def _draw_quadruped(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator, species: str) -> None:
    cv = ctx.canvas
    pal = ctx.palette
    defaults = {
        "cat": (0.85, 0.52, 0.22), "dog": (0.62, 0.42, 0.24), "fox": (0.88, 0.42, 0.12), "wolf": (0.48, 0.50, 0.55),
        "lion": (0.86, 0.64, 0.28), "tiger": (0.90, 0.52, 0.14), "bear": (0.42, 0.28, 0.18), "panda": (0.94, 0.94, 0.95),
        "rabbit": (0.92, 0.90, 0.86), "deer": (0.68, 0.48, 0.30), "horse": (0.45, 0.30, 0.18), "cow": (0.92, 0.90, 0.86),
        "sheep": (0.93, 0.91, 0.86), "elephant": (0.56, 0.56, 0.60), "giraffe": (0.90, 0.72, 0.32),
        "monkey": (0.52, 0.36, 0.22), "mouse": (0.62, 0.60, 0.58), "squirrel": (0.72, 0.42, 0.2),
        "hedgehog": (0.50, 0.40, 0.30), "raccoon": (0.55, 0.55, 0.58),
    }
    light, base, dark = _colors(ctx, obj, defaults.get(species, (0.7, 0.55, 0.35)))
    attrs = set(obj.attributes) if obj is not None else set()
    sitting = "sitting" in attrs
    sleeping = "sleeping" in attrs
    running = "running" in attrs
    big = species in ("elephant", "bear", "horse", "cow", "giraffe", "lion", "tiger")
    slender = species in ("deer", "fox", "cat", "mouse", "squirrel", "rabbit")
    fluffy = species in ("sheep", "rabbit", "panda") or "fluffy" in attrs
    lx = ctx.light_pos[0]
    d = 1 if rng.random() < 0.5 else -1  # facing direction
    soft_shadow(cv, x, y + h * 0.01, h * 0.46, h * 0.06, 0.36, pal.shadow)

    body_len = {"cat": 0.9, "dog": 0.95, "fox": 1.0, "wolf": 1.0, "lion": 0.95, "tiger": 1.0, "bear": 0.9,
                "panda": 0.85, "rabbit": 0.62, "deer": 0.82, "horse": 1.0, "cow": 0.95, "sheep": 0.8,
                "elephant": 0.95, "giraffe": 0.75, "monkey": 0.72, "mouse": 0.7, "squirrel": 0.62,
                "hedgehog": 0.72, "raccoon": 0.8}.get(species, 0.9)
    body_h_frac = 0.40 if not big else 0.48
    if species == "giraffe":
        body_h_frac = 0.30
    body_rx = h * body_len * 0.36
    body_ry = h * body_h_frac * 0.5
    leg_len = h * (0.44 if species not in ("rabbit", "hedgehog", "mouse", "squirrel") else 0.22)
    if species in ("deer", "horse", "giraffe"):
        leg_len = h * 0.56
    if species == "giraffe":
        leg_len = h * 0.46
    body_cy = y - leg_len - body_ry * 0.55
    if sitting:
        body_cy = y - h * 0.34
        leg_len = h * 0.1
    if sleeping:
        body_cy = y - h * 0.16

    # tail (behind body)
    tail_base = (x - d * body_rx * 0.92, body_cy - body_ry * 0.1)
    if species in ("cat", "monkey", "mouse"):
        tip = (tail_base[0] - d * body_rx * 0.9, tail_base[1] - body_ry * (1.6 if species != "mouse" else 0.4))
        mid = (tail_base[0] - d * body_rx * 1.1, tail_base[1] - body_ry * 0.2)
        pts = [tail_base, mid, ((mid[0] + tip[0]) / 2, (mid[1] + tip[1]) / 2), tip]
        cv.polyline(pts, mix(base, dark, 0.2), h * 0.045, opacity=0.97)
    elif species in ("fox", "squirrel", "wolf", "raccoon"):
        tail_r = body_ry * (1.15 if species in ("fox", "squirrel") else 0.55)
        tx = tail_base[0] - d * body_rx * 0.55
        ty = tail_base[1] - body_ry * 0.5
        tpts = smooth_closed_blob(tx, ty, tail_r * 0.75 * cv.h / cv.w, tail_r, n=16, wobble=0.12, rng=rng)
        cv.polygon(tpts, base if species != "fox" else mix(base, (1, 1, 1), 0.2), 0.97, feather=1.0)
        if species == "fox":
            cv.ellipse(tx - d * tail_r * 0.35 * cv.h / cv.w, ty - tail_r * 0.2, tail_r * 0.35 * cv.h / cv.w, tail_r * 0.4, (0.98, 0.96, 0.92), 0.95, feather=1.0)
        if species == "raccoon":
            for k in range(3):
                cv.line(tx - tail_r * 0.5 + k * tail_r * 0.4, ty - tail_r * 0.8, tx - tail_r * 0.5 + k * tail_r * 0.4, ty + tail_r * 0.8, dark, h * 0.03, opacity=0.7)
    elif species == "lion":
        cv.polyline([tail_base, (tail_base[0] - d * body_rx * 0.5, tail_base[1] + body_ry * 0.6), (tail_base[0] - d * body_rx * 0.6, tail_base[1] + body_ry * 1.2)], base, h * 0.035)
        cv.circle(tail_base[0] - d * body_rx * 0.6, tail_base[1] + body_ry * 1.3, h * 0.045, dark, 0.97)
    elif species in ("horse", "cow", "deer", "giraffe"):
        cv.polyline([tail_base, (tail_base[0] - d * body_rx * 0.15, tail_base[1] + body_ry * 1.2)], dark, h * 0.035, opacity=0.95)
    elif species == "rabbit":
        cv.circle(tail_base[0] - d * body_rx * 0.1, tail_base[1] + body_ry * 0.2, h * 0.055, (0.98, 0.97, 0.95), 0.97)

    # legs
    n_legs = 4
    leg_w = h * (0.055 if not big else 0.075)
    if sleeping:
        # curled up: no legs visible
        pass
    elif sitting:
        # haunches + straight front legs
        cv.ellipse(x - d * body_rx * 0.25, y - h * 0.17, body_rx * 0.72, body_ry * 1.15, base, 0.98, feather=1.0)
        for k in range(2):
            fx = x + d * body_rx * (0.25 + 0.14 * k)
            cv.polyline([(fx, y - h * 0.26), (fx + d * h * 0.02, y - h * 0.03)], mix(base, light, 0.1), leg_w * 1.15, opacity=0.98)
            cv.ellipse(fx + d * h * 0.035, y - h * 0.015, h * 0.06 * cv.h / cv.w, h * 0.025, mix(base, light, 0.15), 0.98)
    else:
        for i in range(n_legs):
            front = i >= 2
            px = x + d * body_rx * (0.62 if front else -0.62) + rng.uniform(-0.05, 0.05) * body_rx
            py = body_cy + body_ry * 0.35
            if running:
                off = d * h * (0.10 if (i % 2 == 0) else -0.06)
                foot = (px + off, y - h * (0.0 if i % 2 == 0 else 0.06))
            else:
                foot = (px + rng.uniform(-0.01, 0.01), y)
            col = base if front else mix(base, dark, 0.3)
            cv.polyline([(px, py), ((px + foot[0]) / 2, (py + foot[1]) / 2), foot], col, leg_w, opacity=0.98)
            cv.ellipse(foot[0] + d * h * 0.015, foot[1] - h * 0.01, leg_w * 0.9 * cv.h / cv.w, leg_w * 0.55, mix(col, dark, 0.3), 0.97)

    # body
    if sleeping:
        body_pts = smooth_closed_blob(x, body_cy, body_rx * 1.1, body_ry * 1.25, n=20)
        cv.polygon(body_pts, base, 0.98, feather=1.2)
    else:
        bm = poly_mask(cv, smooth_closed_blob(x, body_cy, body_rx, body_ry, n=24), feather=1.2)
        mask_gradient_h(cv, bm, light if lx < x else base, base if lx < x else light, 0.98)
        # belly
        cv.ellipse(x, body_cy + body_ry * 0.55, body_rx * 0.72 * cv.h / cv.w, body_ry * 0.42, mix(base, (1, 1, 1), 0.35), 0.5, feather=2.0)
    if species == "sheep" or (fluffy and species not in ("panda",)):
        # wool clouds
        for _ in range(int(14 * ctx.detail) + 5):
            ang = rng.uniform(0, 2 * np.pi)
            rad = rng.uniform(0.3, 1.0)
            wx = x + np.cos(ang) * rad * body_rx * 0.85
            wy = body_cy + np.sin(ang) * rad * body_ry * 0.8
            cv.circle(wx, wy, rng.uniform(0.10, 0.16) * h, mix(base, (1, 1, 1), rng.uniform(0.2, 0.5)), 0.92, feather=1.2)
    if species == "panda":
        # black patches: ears, eye patches, shoulders, legs
        for side in (-1, 1):
            cv.ellipse(x + d * body_rx * 0.6 + side * 0.03, body_cy - body_ry * 0.15, body_rx * 0.22 * cv.h / cv.w, body_ry * 0.6, (0.1, 0.1, 0.12), 0.9, feather=1.5)
    if species == "tiger":
        for k in range(6):
            sx = x - body_rx * 0.7 + k * body_rx * 0.28
            cv.polyline([(sx, body_cy - body_ry * 0.75), (sx + body_rx * 0.08, body_cy - body_ry * 0.2), (sx, body_cy + body_ry * 0.35)],
                        (0.12, 0.08, 0.06), h * 0.026, opacity=0.85)
    if species == "giraffe":
        for _ in range(10):
            gx = x + rng.uniform(-0.8, 0.8) * body_rx
            gy = body_cy + rng.uniform(-0.7, 0.7) * body_ry
            cv.ellipse(gx, gy, h * rng.uniform(0.025, 0.045), h * rng.uniform(0.03, 0.05), (0.45, 0.28, 0.12), 0.8, feather=0.8)
    if species == "cow":
        for _ in range(4):
            cv.ellipse(x + rng.uniform(-0.7, 0.7) * body_rx, body_cy + rng.uniform(-0.6, 0.6) * body_ry, h * rng.uniform(0.05, 0.09), h * rng.uniform(0.05, 0.08), (0.15, 0.13, 0.12), 0.85, feather=1.2)
    if species == "hedgehog":
        for _ in range(24):
            ang = np.pi + rng.uniform(0, np.pi)
            hx0 = x + np.cos(ang) * body_rx * 0.75
            hy0 = body_cy + np.sin(ang) * body_ry * 0.6
            cv.line(hx0, hy0, hx0 + np.cos(ang) * h * 0.07, hy0 + np.sin(ang) * h * 0.07, dark, h * 0.018, opacity=0.85)

    # neck + head
    neck_len = h * (0.10 if species not in ("giraffe", "deer", "horse", "swan") else 0.0)
    head_r = h * (0.155 if not big else 0.16)
    if species == "giraffe":
        neck_len = h * 0.26
    hx = x + d * (body_rx * 0.78 + neck_len * 0.5)
    hy = body_cy - body_ry * 0.55 - neck_len
    if species == "elephant":
        hx = x + d * body_rx * 0.85
        hy = body_cy - body_ry * 0.2
    if species == "giraffe":
        hy = body_cy - body_ry * 0.4 - neck_len
    if sitting:
        hx = x + d * body_rx * 0.45
        hy = y - h * 0.80
    if sleeping:
        hx = x + d * body_rx * 0.75
        hy = body_cy + body_ry * 0.1
    # neck shape
    if neck_len > 0:
        cv.polyline([(x + d * body_rx * 0.62, body_cy - body_ry * 0.25), (hx, hy + head_r * 0.4)], base, h * 0.09, opacity=0.98)
        if species == "horse":
            for k in range(4):
                cv.line(hx - d * head_r * 0.2, hy - head_r * 0.2 + k * head_r * 0.28, hx - d * head_r * 0.85, hy - head_r * 0.1 + k * head_r * 0.28, dark, h * 0.03, opacity=0.8)
    # ears behind head
    if species in ("cat", "fox", "wolf", "dog", "lion", "tiger", "rabbit", "squirrel", "mouse", "deer", "horse", "cow", "panda", "bear", "raccoon"):
        for side in (-1, 1):
            if species == "rabbit":
                cv.ellipse(hx + side * head_r * 0.35, hy - head_r * 1.25, head_r * 0.22 * cv.h / cv.w, head_r * 0.85, base, 0.97, feather=0.8)
                cv.ellipse(hx + side * head_r * 0.35, hy - head_r * 1.2, head_r * 0.11 * cv.h / cv.w, head_r * 0.55, mix(base, (1, 0.7, 0.75), 0.5), 0.9, feather=0.8)
            elif species in ("bear", "panda", "mouse", "monkey", "raccoon"):
                cv.circle(hx + side * head_r * 0.65, hy - head_r * 0.62, head_r * 0.32, mix(base, dark, 0.15), 0.97, feather=0.7)
            else:
                pts = [(hx + side * head_r * 0.25, hy - head_r * 0.5), (hx + side * head_r * 0.62, hy - head_r * (1.15 if species in ("cat", "fox", "wolf") else 0.95)),
                       (hx + side * head_r * 0.82, hy - head_r * 0.25)]
                cv.polygon(pts, mix(base, dark, 0.15), 0.97, feather=0.7)
                if species in ("cat", "fox"):
                    cv.polygon([(hx + side * head_r * 0.38, hy - head_r * 0.55), (hx + side * head_r * 0.6, hy - head_r * 0.92), (hx + side * head_r * 0.7, hy - head_r * 0.42)], (0.98, 0.75, 0.78), 0.8)
    # head
    cv.ellipse(hx, hy, head_r * 1.0 * cv.h / cv.w, head_r, base, 0.99, feather=0.9)
    # head shading
    sh = radial_mask(cv, hx + (-head_r * 0.5 if lx < hx else head_r * 0.5), hy + head_r * 0.2, head_r * 1.1, head_r * 1.1, power=1.6)
    cv.paint_mask(sh.astype(np.float32), dark, 0.3, "normal")
    # mane (lion) — drawn after head partly
    if species == "lion":
        for _ in range(int(16 * ctx.detail) + 6):
            ang = rng.uniform(0, 2 * np.pi)
            rad = rng.uniform(0.85, 1.35) * head_r
            cv.circle(hx + np.cos(ang) * rad * cv.h / cv.w * 0.9, hy + np.sin(ang) * rad * 0.9, head_r * rng.uniform(0.34, 0.5), mix(base, dark, 0.55), 0.95, feather=1.0)
        cv.ellipse(hx, hy, head_r * cv.h / cv.w, head_r, base, 0.99, feather=0.9)
    # muzzle
    if species in ("dog", "fox", "wolf", "cat", "tiger", "lion", "bear", "panda", "rabbit", "mouse", "squirrel", "horse", "cow", "deer", "giraffe", "raccoon", "hedgehog", "sheep", "elephant", "monkey"):
        snout = head_r * (0.55 if species not in ("fox", "wolf", "dog", "horse", "cow", "deer") else 0.72)
        my = hy + head_r * 0.28
        cv.ellipse(hx + d * snout * 0.55, my, snout * 0.62 * cv.h / cv.w, snout * 0.42, mix(base, (1, 1, 1), 0.45), 0.9, feather=1.2)
        # nose
        cv.ellipse(hx + d * snout * 0.95, my - head_r * 0.08, head_r * 0.14 * cv.h / cv.w, head_r * 0.11, (0.12, 0.08, 0.08), 0.98, feather=0.4)
    if species == "elephant":
        # trunk
        pts = [(hx + d * head_r * 0.7, hy + head_r * 0.1), (hx + d * head_r * 1.25, hy + head_r * 0.5), (hx + d * head_r * 1.2, hy + head_r * 1.2),
               (hx + d * head_r * 0.85, hy + head_r * 1.6)]
        cv.polyline(pts, base, head_r * 0.42, opacity=0.98)
        # big ears
        cv.ellipse(hx - d * head_r * 0.45, hy, head_r * 0.75 * cv.h / cv.w, head_r * 0.95, mix(base, dark, 0.12), 0.97, feather=1.0)
        cv.ellipse(hx - d * head_r * 0.5, hy + head_r * 0.05, head_r * 0.45 * cv.h / cv.w, head_r * 0.65, mix(base, (1, 0.75, 0.8), 0.3), 0.55, feather=1.2)
        # tusks
        for side in (-1, 1):
            cv.polyline([(hx + d * head_r * 0.55, hy + head_r * 0.5), (hx + d * head_r * 0.95 + side * head_r * 0.15, hy + head_r * 0.95)], (0.96, 0.94, 0.86), head_r * 0.14)
    if species == "deer" and "antlers" not in attrs:
        pass
    if species in ("deer", "moose", "elk", "reindeer"):
        for side in (-1, 1):
            base_pt = (hx + side * head_r * 0.3, hy - head_r * 0.75)
            cv.polyline([base_pt, (base_pt[0] + side * head_r * 0.25, base_pt[1] - head_r * 0.7), (base_pt[0] + side * head_r * 0.5, base_pt[1] - head_r * 1.25)], (0.55, 0.4, 0.25), head_r * 0.13)
            cv.line(base_pt[0] + side * head_r * 0.2, base_pt[1] - head_r * 0.45, base_pt[0] + side * head_r * 0.55, base_pt[1] - head_r * 0.55, (0.55, 0.4, 0.25), head_r * 0.1)
    if species == "giraffe":
        for side in (-1, 1):
            cv.line(hx + side * head_r * 0.35, hy - head_r * 0.85, hx + side * head_r * 0.35, hy - head_r * 1.2, dark, head_r * 0.16)
            cv.circle(hx + side * head_r * 0.35, hy - head_r * 1.22, head_r * 0.13, dark, 0.95)
    if species == "cow":
        for side in (-1, 1):
            cv.polyline([(hx + side * head_r * 0.35, hy - head_r * 0.7), (hx + side * head_r * 0.65, hy - head_r * 1.05), (hx + side * head_r * 0.55, hy - head_r * 1.3)], (0.92, 0.88, 0.75), head_r * 0.15)
    if species == "rabbit":
        pass
    # eyes
    ey = hy - head_r * 0.12
    ex = hx + d * head_r * 0.28
    if sleeping:
        cv.polyline([(ex - head_r * 0.18, ey), (ex, ey + head_r * 0.1), (ex + head_r * 0.18, ey)], (0.1, 0.08, 0.08), head_r * 0.07)
    else:
        _eye(cv, ex, ey, head_r * 0.15, ctx.style == "anime")
        if species in ("cat", "fox", "tiger", "lion", "wolf", "dog", "panda", "raccoon"):
            cv.polyline([(ex - head_r * 0.15, ey - head_r * 0.14), (ex + d * head_r * 0.05, ey - head_r * 0.22)], (0.1, 0.08, 0.08), head_r * 0.05, opacity=0.8)
    if species == "panda":
        cv.ellipse(hx + d * head_r * 0.3, ey, head_r * 0.3 * cv.h / cv.w, head_r * 0.28, (0.1, 0.1, 0.12), 0.85, feather=1.2)
        _eye(cv, ex, ey, head_r * 0.15)
    if species == "raccoon":
        cv.ellipse(hx + d * head_r * 0.2, ey + head_r * 0.05, head_r * 0.5 * cv.h / cv.w, head_r * 0.25, (0.12, 0.12, 0.14), 0.8, feather=1.2)
        _eye(cv, ex, ey, head_r * 0.15)
    # whiskers
    if species in ("cat", "mouse", "rabbit", "fox", "tiger", "lion"):
        for k in range(3):
            wx0 = hx + d * head_r * 0.7
            wy0 = hy + head_r * 0.28 + k * head_r * 0.05
            cv.line(wx0, wy0, wx0 + d * head_r * 0.75, wy0 - head_r * (0.18 - k * 0.18), (0.95, 0.95, 0.95), head_r * 0.03, opacity=0.7)
    # extra: tiger face stripes
    if species == "tiger":
        for k in range(3):
            cv.line(hx - d * head_r * 0.55, hy - head_r * 0.55 + k * head_r * 0.22, hx - d * head_r * 0.25, hy - head_r * 0.5 + k * head_r * 0.22, (0.12, 0.08, 0.06), head_r * 0.1, opacity=0.85)


# ----------------------------------------------------------------------- birds
def _draw_bird(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator, species: str) -> None:
    cv = ctx.canvas
    pal = ctx.palette
    defaults = {
        "owl": (0.55, 0.40, 0.26), "eagle": (0.42, 0.30, 0.20), "bird": (0.30, 0.55, 0.85), "penguin": (0.12, 0.12, 0.16),
        "swan": (0.96, 0.96, 0.97), "duck": (0.92, 0.82, 0.30), "parrot": (0.2, 0.72, 0.35), "flamingo": (0.98, 0.52, 0.62),
        "peacock": (0.15, 0.45, 0.75), "hummingbird": (0.2, 0.75, 0.45), "crow": (0.1, 0.1, 0.12), "raven": (0.08, 0.08, 0.1),
    }
    light, base, dark = _colors(ctx, obj, defaults.get(species, (0.4, 0.6, 0.85)))
    attrs = set(obj.attributes) if obj is not None else set()
    flying = "flying" in attrs or species == "hummingbird"
    d = 1 if rng.random() < 0.5 else -1
    soft_shadow(cv, x, y + h * 0.01, h * 0.28, h * 0.045, 0.3 if not flying else 0.15, pal.shadow)

    if species in ("penguin",):
        body_h = h * 0.86
        cv.ellipse(x, y - body_h * 0.5, body_h * 0.30 * cv.h / cv.w, body_h * 0.5, base, 0.98, feather=1.0)
        cv.ellipse(x + d * body_h * 0.06, y - body_h * 0.45, body_h * 0.20 * cv.h / cv.w, body_h * 0.36, (0.96, 0.96, 0.97), 0.95, feather=1.0)
        cv.circle(x, y - body_h * 0.92, body_h * 0.2, base, 0.98)
        cv.ellipse(x, y - body_h * 0.86, body_h * 0.13 * cv.h / cv.w, body_h * 0.14, (0.96, 0.96, 0.97), 0.95, feather=0.8)
        for side in (-1, 1):
            _eye(cv, x + side * body_h * 0.085, y - body_h * 0.95, body_h * 0.035)
        cv.polygon([(x + d * body_h * 0.1, y - body_h * 0.9), (x + d * body_h * 0.26, y - body_h * 0.86), (x + d * body_h * 0.1, y - body_h * 0.82)], (0.95, 0.6, 0.15), 0.97)
        cv.ellipse(x + d * body_h * 0.28, y - body_h * 0.45, body_h * 0.09 * cv.h / cv.w, body_h * 0.24, dark, 0.95, feather=0.8)
        for side in (-1, 1):
            cv.ellipse(x + side * body_h * 0.14, y - body_h * 0.02, body_h * 0.11 * cv.h / cv.w, body_h * 0.035, (0.95, 0.6, 0.15), 0.97)
        return

    if species in ("flamingo",):
        # long legs
        for side in (-1, 1):
            cv.line(x + side * h * 0.05, y - h * 0.45, x + side * h * 0.03, y, (0.95, 0.55, 0.6), h * 0.02)
        # body
        cv.ellipse(x, y - h * 0.52, h * 0.26 * cv.h / cv.w, h * 0.16, base, 0.98, feather=1.0)
        # neck curve
        pts = [(x + d * h * 0.15, y - h * 0.55), (x + d * h * 0.28, y - h * 0.75), (x + d * h * 0.22, y - h * 0.92)]
        cv.polyline(pts, base, h * 0.06)
        cv.circle(x + d * h * 0.22, y - h * 0.94, h * 0.07, base, 0.98)
        cv.polygon([(x + d * h * 0.27, y - h * 0.95), (x + d * h * 0.40, y - h * 0.90), (x + d * h * 0.27, y - h * 0.885)], (0.15, 0.12, 0.12), 0.97)
        _eye(cv, x + d * h * 0.24, y - h * 0.96, h * 0.016)
        return

    if species == "peacock":
        # fan tail
        for k in range(11):
            ang = -np.pi * 0.5 + (k - 5) * 0.24
            ln = h * rng.uniform(0.65, 0.85)
            ex, ey = x - d * 0.0 + np.cos(ang) * ln * 0.9, y - h * 0.45 + np.sin(ang) * ln * 0.75
            cv.polyline([(x, y - h * 0.45), (ex, ey)], mix(base, (0.2, 0.75, 0.6), 0.5), h * 0.06, opacity=0.85)
            cv.circle(ex, ey, h * 0.05, (0.95, 0.78, 0.2), 0.9)
            cv.circle(ex, ey, h * 0.028, (0.15, 0.35, 0.65), 0.95)
        cv.ellipse(x, y - h * 0.42, h * 0.16 * cv.h / cv.w, h * 0.2, base, 0.98)
        cv.polyline([(x, y - h * 0.6), (x + d * h * 0.05, y - h * 0.82)], base, h * 0.07)
        cv.circle(x + d * h * 0.05, y - h * 0.86, h * 0.06, base, 0.98)
        cv.polygon([(x + d * h * 0.1, y - h * 0.87), (x + d * h * 0.2, y - h * 0.84), (x + d * h * 0.1, y - h * 0.82)], (0.9, 0.75, 0.25), 0.97)
        _eye(cv, x + d * h * 0.07, y - h * 0.87, h * 0.014)
        for side in (-1, 1):
            cv.line(x + side * h * 0.03, y - h * 0.22, x + side * h * 0.03, y, (0.7, 0.55, 0.3), h * 0.018)
        return

    # generic songbird / owl / eagle / swan / duck / parrot
    body_r = h * 0.28
    by = y - h * 0.38
    if species == "swan":
        by = y - h * 0.42
        cv.ellipse(x, by, body_r * 1.5 * cv.h / cv.w, body_r * 0.9, base, 0.98, feather=1.0)
        pts = [(x + d * body_r * 1.0, by - body_r * 0.1), (x + d * body_r * 1.45, by - body_r * 1.3), (x + d * body_r * 1.05, by - body_r * 1.75)]
        cv.polyline(pts, base, h * 0.055)
        cv.circle(x + d * body_r * 1.05, by - body_r * 1.78, h * 0.055, base, 0.98)
        cv.polygon([(x + d * body_r * 1.15, by - body_r * 1.8), (x + d * body_r * 1.6, by - body_r * 1.72), (x + d * body_r * 1.15, by - body_r * 1.68)], (0.95, 0.55, 0.15), 0.97)
        _eye(cv, x + d * body_r * 1.12, by - body_r * 1.82, h * 0.015)
        # wing
        cv.ellipse(x - d * body_r * 0.25, by - body_r * 0.1, body_r * 0.95 * cv.h / cv.w, body_r * 0.55, mix(base, light, 0.3), 0.8, feather=1.2)
        cv.line(x - d * body_r * 0.3, by + body_r * 0.55, x - d * body_r * 0.3, y, (0.95, 0.55, 0.15), h * 0.018)
        return
    if species == "owl":
        cv.ellipse(x, by, body_r * 1.05 * cv.h / cv.w, body_r * 1.25, base, 0.98, feather=1.0)
        cv.ellipse(x, by + body_r * 0.2, body_r * 0.65 * cv.h / cv.w, body_r * 0.85, mix(base, (1, 1, 1), 0.35), 0.7, feather=1.5)
        # ear tufts
        for side in (-1, 1):
            cv.polygon([(x + side * body_r * 0.55, by - body_r * 0.8), (x + side * body_r * 0.75, by - body_r * 1.4), (x + side * body_r * 0.25, by - body_r * 0.95)], base, 0.97)
        for side in (-1, 1):
            cv.circle(x + side * body_r * 0.38, by - body_r * 0.45, body_r * 0.34, (0.96, 0.93, 0.8), 0.95, feather=0.6)
            _eye(cv, x + side * body_r * 0.38, by - body_r * 0.45, body_r * 0.19)
        cv.polygon([(x - body_r * 0.12, by - body_r * 0.25), (x + body_r * 0.12, by - body_r * 0.25), (x, by + body_r * 0.05)], (0.95, 0.65, 0.2), 0.97)
        for side in (-1, 1):
            cv.ellipse(x + side * body_r * 0.32, y - h * 0.02, body_r * 0.2 * cv.h / cv.w, h * 0.02, (0.95, 0.65, 0.2), 0.95)
        cv.ellipse(x - d * body_r * 0.2, by, body_r * 0.5 * cv.h / cv.w, body_r * 0.9, mix(base, dark, 0.25), 0.85, feather=1.0)
        return
    if species == "eagle":
        # perched eagle
        cv.ellipse(x, by, body_r * 1.05 * cv.h / cv.w, body_r * 1.2, base, 0.98, feather=1.0)
        cv.ellipse(x, by + body_r * 0.15, body_r * 0.6 * cv.h / cv.w, body_r * 0.8, mix(base, (1, 1, 1), 0.55), 0.85, feather=1.5)
        cv.circle(x + d * body_r * 0.55, by - body_r * 0.95, body_r * 0.52, mix(base, (1, 1, 1), 0.35), 0.98)
        _eye(cv, x + d * body_r * 0.72, by - body_r * 1.02, body_r * 0.11)
        # hooked beak
        cv.polygon([(x + d * body_r * 0.95, by - body_r * 1.05), (x + d * body_r * 1.5, by - body_r * 0.88), (x + d * body_r * 0.98, by - body_r * 0.75), (x + d * body_r * 1.12, by - body_r * 0.88)], (0.95, 0.72, 0.15), 0.97)
        cv.ellipse(x - d * body_r * 0.35, by, body_r * 0.6 * cv.h / cv.w, body_r * 0.95, mix(base, dark, 0.2), 0.9, feather=1.0)
        for side in (-1, 1):
            cv.line(x + side * body_r * 0.25, y - h * 0.08, x + side * body_r * 0.3, y, (0.95, 0.72, 0.15), h * 0.02)
        return
    # generic bird / duck / parrot / hummingbird
    if flying:
        by = y - h * 0.6
        # wings spread
        for side in (-1, 1):
            wpts = [(x, by - body_r * 0.1), (x + side * body_r * 2.2, by - body_r * 1.3), (x + side * body_r * 1.8, by - body_r * 0.3),
                    (x + side * body_r * 0.8, by + body_r * 0.25)]
            cv.polygon(wpts, mix(base, dark, 0.15), 0.95, feather=1.0)
            for k in range(3):
                cv.line(x + side * body_r * 0.6, by - body_r * 0.05, x + side * body_r * (1.9 - k * 0.25), by - body_r * (0.95 - k * 0.35), dark, body_r * 0.07, opacity=0.6)
    # tail
    cv.polygon([(x - d * body_r * 0.85, by), (x - d * body_r * 1.7, by - body_r * 0.3), (x - d * body_r * 1.55, by + body_r * 0.35)], mix(base, dark, 0.25), 0.95)
    # body
    cv.ellipse(x, by, body_r * 1.05 * cv.h / cv.w, body_r, base, 0.98, feather=1.0)
    # belly
    cv.ellipse(x + d * body_r * 0.1, by + body_r * 0.25, body_r * 0.7 * cv.h / cv.w, body_r * 0.6, mix(base, (1, 1, 1), 0.4), 0.55, feather=1.8)
    # wing
    wcol = mix(base, dark, 0.25)
    if species == "parrot":
        wcol = rng.choice(np.array([(0.95, 0.3, 0.2), (0.95, 0.8, 0.2), (0.25, 0.6, 0.95)], dtype=np.float32))
        wcol = tuple(float(c) for c in wcol)
    cv.ellipse(x - d * body_r * 0.15, by, body_r * 0.7 * cv.h / cv.w, body_r * 0.55, wcol, 0.9, feather=1.0)
    # head
    hy = by - body_r * (1.05 if species not in ("duck", "hummingbird") else 0.75)
    hx = x + d * body_r * (0.35 if species not in ("duck",) else 0.55)
    cv.circle(hx, hy, body_r * 0.56, mix(base, light, 0.15), 0.98)
    _eye(cv, hx + d * body_r * 0.22, hy - body_r * 0.05, body_r * 0.13, ctx.style == "anime")
    # beak
    if species == "duck":
        cv.ellipse(hx + d * body_r * 0.55, hy + body_r * 0.1, body_r * 0.42 * cv.h / cv.w, body_r * 0.16, (0.95, 0.62, 0.15), 0.97)
    elif species == "hummingbird":
        cv.line(hx + d * body_r * 0.45, hy, hx + d * body_r * 1.6, hy - body_r * 0.05, (0.15, 0.12, 0.1), body_r * 0.12)
    else:
        cv.polygon([(hx + d * body_r * 0.45, hy - body_r * 0.08), (hx + d * body_r * 0.95, hy + body_r * 0.05), (hx + d * body_r * 0.45, hy + body_r * 0.16)], (0.95, 0.68, 0.2), 0.97)
    # legs
    if not flying:
        for side in (-1, 1):
            cv.line(x + side * body_r * 0.2, by + body_r * 0.85, x + side * body_r * 0.22, y, (0.55, 0.38, 0.2), h * 0.018)
            cv.line(x + side * body_r * 0.22, y, x + side * body_r * 0.22 + d * h * 0.04, y + h * 0.005, (0.55, 0.38, 0.2), h * 0.016)


# ---------------------------------------------------------------- marine life
def _draw_fish(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator, species: str) -> None:
    cv = ctx.canvas
    pal = ctx.palette
    defaults = {"fish": (0.95, 0.55, 0.2), "shark": (0.5, 0.55, 0.62), "whale": (0.25, 0.45, 0.7), "dolphin": (0.45, 0.62, 0.8)}
    light, base, dark = _colors(ctx, obj, defaults.get(species, (0.95, 0.55, 0.2)))
    d = 1 if rng.random() < 0.5 else -1
    if species in ("whale", "dolphin"):
        soft_shadow(cv, x, y + h * 0.01, h * 0.45, h * 0.05, 0.2, pal.shadow)
        body_rx, body_ry = h * 0.42, h * 0.19
        cy = y - h * 0.42
        cv.ellipse(x, cy, body_rx * cv.h / cv.w, body_ry, base, 0.98, feather=1.2)
        cv.ellipse(x, cy + body_ry * 0.45, body_rx * 0.8 * cv.h / cv.w, body_ry * 0.5, mix(base, (1, 1, 1), 0.45), 0.75, feather=2.0)
        # tail fluke
        tx = x - d * body_rx
        cv.polygon([(tx, cy), (tx - d * h * 0.16, cy - h * 0.12), (tx - d * h * 0.1, cy + h * 0.02), (tx - d * h * 0.18, cy + h * 0.12)], mix(base, dark, 0.2), 0.97, feather=1.0)
        # dorsal fin
        cv.polygon([(x - d * body_rx * 0.1, cy - body_ry * 0.85), (x + d * body_rx * 0.15, cy - body_ry * 1.8), (x + d * body_rx * 0.35, cy - body_ry * 0.75)], mix(base, dark, 0.2), 0.95)
        # eye + smile
        ex = x + d * body_rx * 0.62
        _eye(cv, ex, cy - body_ry * 0.15, h * 0.02)
        cv.polyline([(x + d * body_rx * 0.98, cy + body_ry * 0.1), (x + d * body_rx * 0.78, cy + body_ry * 0.35), (x + d * body_rx * 0.5, cy + body_ry * 0.38)], dark, h * 0.012, opacity=0.7)
        if species == "whale":
            # spout
            for k in range(4):
                ang = -np.pi * 0.5 + (k - 1.5) * 0.35
                cv.line(x + d * body_rx * 0.35, cy - body_ry * 0.85, x + d * body_rx * 0.35 + np.cos(ang) * h * 0.18, cy - body_ry * 0.85 + np.sin(ang) * h * 0.18, (0.85, 0.95, 1.0), h * 0.018, opacity=0.6)
        return
    if species == "shark":
        cy = y - h * 0.45
        body_rx, body_ry = h * 0.42, h * 0.13
        cv.ellipse(x, cy, body_rx * cv.h / cv.w, body_ry, base, 0.98, feather=1.0)
        cv.polygon([(x + d * body_rx * 0.95, cy), (x + d * body_rx * 1.45, cy + body_ry * 0.4), (x + d * body_rx * 0.9, cy + body_ry * 0.85)], mix(base, (1, 1, 1), 0.4), 0.95)
        cv.polygon([(x - d * body_rx * 0.1, cy - body_ry * 0.8), (x - d * body_rx * 0.3, cy - body_ry * 2.6), (x + d * body_rx * 0.2, cy - body_ry * 0.8)], mix(base, dark, 0.25), 0.97)
        cv.polygon([(x - d * body_rx, cy), (x - d * body_rx * 1.5, cy - body_ry * 1.2), (x - d * body_rx * 1.3, cy), (x - d * body_rx * 1.5, cy + body_ry * 0.9)], base, 0.96)
        _eye(cv, x + d * body_rx * 0.55, cy - body_ry * 0.2, h * 0.018)
        # teeth line
        for k in range(4):
            tx = x + d * body_rx * (0.85 + k * 0.05)
            cv.line(tx, cy + body_ry * 0.55, tx + d * h * 0.01, cy + body_ry * 0.75, (1, 1, 1), h * 0.01, opacity=0.85)
        return
    # generic fish (goldfish, koi, clownfish)
    cy = y - h * 0.5
    body_rx, body_ry = h * 0.30, h * 0.19
    cv.ellipse(x, cy, body_rx * cv.h / cv.w, body_ry, base, 0.98, feather=1.0)
    # tail fin
    tx = x - d * body_rx * 0.9
    cv.polygon([(tx, cy), (tx - d * body_rx * 0.9, cy - body_ry * 1.1), (tx - d * body_rx * 0.55, cy), (tx - d * body_rx * 0.9, cy + body_ry * 1.1)], mix(base, light, 0.2), 0.93, feather=1.0)
    # dorsal + belly fins
    cv.polygon([(x - d * body_rx * 0.3, cy - body_ry * 0.85), (x, cy - body_ry * 1.55), (x + d * body_rx * 0.35, cy - body_ry * 0.75)], mix(base, dark, 0.15), 0.93, feather=0.9)
    cv.polygon([(x - d * body_rx * 0.1, cy + body_ry * 0.85), (x + d * body_rx * 0.1, cy + body_ry * 1.35), (x + d * body_rx * 0.35, cy + body_ry * 0.7)], mix(base, light, 0.2), 0.9, feather=0.9)
    # belly
    cv.ellipse(x, cy + body_ry * 0.35, body_rx * 0.75 * cv.h / cv.w, body_ry * 0.5, mix(base, (1, 1, 1), 0.4), 0.5, feather=1.8)
    # stripes / scales
    if species in ("fish", "clownfish", "koi", "goldfish"):
        for k in range(3):
            sx = x - d * body_rx * 0.4 + k * body_rx * 0.42
            cv.polyline([(sx, cy - body_ry * 0.8), (sx + d * body_rx * 0.08, cy), (sx, cy + body_ry * 0.8)], mix(base, (1, 1, 1), 0.55), h * 0.035, opacity=0.5)
    # eye
    _eye(cv, x + d * body_rx * 0.62, cy - body_ry * 0.18, h * 0.028, ctx.style == "anime")
    cv.polyline([(x + d * body_rx * 0.95, cy + body_ry * 0.15), (x + d * body_rx * 0.72, cy + body_ry * 0.28)], dark, h * 0.012, opacity=0.6)


def _draw_octopus(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv = ctx.canvas
    light, base, dark = _colors(ctx, obj, (0.6, 0.3, 0.7))
    cy = y - h * 0.62
    # tentacles
    for k in range(6):
        ang0 = np.pi * (0.1 + 0.16 * k)
        pts = [(x + np.cos(ang0) * h * 0.12, cy + h * 0.1)]
        for j in range(1, 5):
            t = j / 4
            px = x + np.cos(ang0) * h * (0.12 + 0.38 * t) + np.sin(t * 6 + k) * h * 0.03
            py = cy + h * (0.12 + 0.32 * t) + np.sin(t * 4 + k) * h * 0.03
            pts.append((px, min(py, y)))
        cv.polyline(pts, mix(base, dark, 0.2 if k % 2 else 0.0), h * 0.055, opacity=0.95)
    cv.ellipse(x, cy, h * 0.26 * cv.h / cv.w, h * 0.3, base, 0.98, feather=1.2)
    cv.ellipse(x - h * 0.06, cy - h * 0.08, h * 0.1 * cv.h / cv.w, h * 0.12, light, 0.4, feather=2.0)
    for side in (-1, 1):
        _eye(cv, x + side * h * 0.11 * cv.h / cv.w, cy + h * 0.03, h * 0.045, ctx.style == "anime")


def _draw_turtle(ctx: RenderContext, obj, x, y, h, rng):
    cv = ctx.canvas
    light, base, dark = _colors(ctx, obj, (0.3, 0.55, 0.32))
    cy = y - h * 0.32
    # legs
    for side in (-1, 1):
        cv.ellipse(x + side * h * 0.26, y - h * 0.06, h * 0.12 * cv.h / cv.w, h * 0.05, mix(base, dark, 0.2), 0.95)
    cv.ellipse(x, cy, h * 0.38 * cv.h / cv.w, h * 0.28, mix(base, dark, 0.15), 0.98, feather=1.0)
    # shell pattern
    for k in range(5):
        ang = 2 * np.pi * k / 5
        cv.ellipse(x + np.cos(ang) * h * 0.16 * cv.h / cv.w, cy + np.sin(ang) * h * 0.1, h * 0.1 * cv.h / cv.w, h * 0.085, mix(base, light, 0.25), 0.7, feather=1.0)
    cv.circle(x, cy, h * 0.07, mix(base, light, 0.35), 0.7, feather=1.0)
    # head
    cv.ellipse(x + h * 0.42 * cv.h / cv.w, cy - h * 0.04, h * 0.1 * cv.h / cv.w, h * 0.085, base, 0.98)
    _eye(cv, x + h * 0.47 * cv.h / cv.w, cy - h * 0.06, h * 0.02)


def _draw_snake(ctx: RenderContext, obj, x, y, h, rng):
    cv = ctx.canvas
    light, base, dark = _colors(ctx, obj, (0.3, 0.6, 0.3))
    pts = []
    for i in range(13):
        t = i / 12
        pts.append((x + np.sin(t * np.pi * 2.2) * h * 0.26 + (t - 0.5) * h * 0.3, y - h * 0.08 - t * h * 0.62))
    cv.polyline(pts, base, h * 0.09, opacity=0.98)
    # pattern
    for i in range(2, 12, 2):
        cv.circle(pts[i][0], pts[i][1], h * 0.035, mix(base, dark, 0.5), 0.7)
    # head
    hx, hy = pts[-1]
    cv.ellipse(hx + h * 0.03, hy, h * 0.08 * cv.h / cv.w, h * 0.055, base, 0.98)
    _eye(cv, hx + h * 0.05, hy - h * 0.015, h * 0.018)
    cv.polyline([(hx + h * 0.1, hy + h * 0.01), (hx + h * 0.16, hy), (hx + h * 0.16, hy + h * 0.03)], (0.9, 0.2, 0.2), h * 0.012)


def _draw_frog(ctx: RenderContext, obj, x, y, h, rng):
    cv = ctx.canvas
    light, base, dark = _colors(ctx, obj, (0.35, 0.65, 0.25))
    cy = y - h * 0.32
    cv.ellipse(x, cy, h * 0.36 * cv.h / cv.w, h * 0.28, base, 0.98, feather=1.0)
    for side in (-1, 1):
        cv.ellipse(x + side * h * 0.3, y - h * 0.05, h * 0.14 * cv.h / cv.w, h * 0.07, mix(base, dark, 0.2), 0.95)
        cv.circle(x + side * h * 0.16 * cv.h / cv.w, cy - h * 0.2, h * 0.085, base, 0.98)
        cv.circle(x + side * h * 0.16 * cv.h / cv.w, cy - h * 0.2, h * 0.05, (0.98, 0.95, 0.8), 0.95)
        _eye(cv, x + side * h * 0.16 * cv.h / cv.w, cy - h * 0.2, h * 0.03)
    cv.polyline([(x - h * 0.16, cy + h * 0.06), (x, cy + h * 0.12), (x + h * 0.16, cy + h * 0.06)], dark, h * 0.02, opacity=0.8)


def _draw_butterfly(ctx: RenderContext, obj, x, y, h, rng):
    cv = ctx.canvas
    light, base, dark = _colors(ctx, obj, (0.95, 0.55, 0.2))
    for side in (-1, 1):
        upper = smooth_closed_blob(x + side * h * 0.22 * cv.h / cv.w, y - h * 0.68, h * 0.24 * cv.h / cv.w, h * 0.22, n=14, wobble=0.12, rng=rng)
        cv.polygon(upper, base, 0.95, feather=0.9)
        lower = smooth_closed_blob(x + side * h * 0.16 * cv.h / cv.w, y - h * 0.42, h * 0.17 * cv.h / cv.w, h * 0.15, n=14, wobble=0.12, rng=rng)
        cv.polygon(lower, mix(base, light, 0.3), 0.93, feather=0.9)
        cv.circle(x + side * h * 0.24 * cv.h / cv.w, y - h * 0.7, h * 0.055, (0.98, 0.92, 0.6), 0.9)
        cv.circle(x + side * h * 0.17 * cv.h / cv.w, y - h * 0.43, h * 0.035, (0.98, 0.92, 0.6), 0.85)
    cv.ellipse(x, y - h * 0.55, h * 0.035 * cv.h / cv.w, h * 0.22, (0.12, 0.1, 0.1), 0.98)
    cv.circle(x, y - h * 0.78, h * 0.035, (0.12, 0.1, 0.1), 0.98)
    for side in (-1, 1):
        cv.polyline([(x, y - h * 0.8), (x + side * h * 0.05 * cv.h / cv.w, y - h * 0.95), (x + side * h * 0.12 * cv.h / cv.w, y - h * 1.0)], (0.12, 0.1, 0.1), h * 0.012)


def _draw_bee(ctx: RenderContext, obj, x, y, h, rng):
    cv = ctx.canvas
    cy = y - h * 0.55
    cv.ellipse(x, cy, h * 0.26 * cv.h / cv.w, h * 0.18, (0.98, 0.82, 0.2), 0.98, feather=0.9)
    for k in (-0.08, 0.04, 0.14):
        cv.ellipse(x + k * h * cv.h / cv.w, cy, h * 0.03 * cv.h / cv.w, h * 0.16, (0.12, 0.1, 0.08), 0.9, feather=0.6)
    cv.ellipse(x, cy - h * 0.2, h * 0.16 * cv.h / cv.w, h * 0.1, (0.85, 0.95, 1.0), 0.6, feather=1.2)
    cv.circle(x + h * 0.25 * cv.h / cv.w, cy - h * 0.02, h * 0.1, (0.15, 0.12, 0.1), 0.98)
    _eye(cv, x + h * 0.29 * cv.h / cv.w, cy - h * 0.04, h * 0.025)


def _draw_spider(ctx: RenderContext, obj, x, y, h, rng):
    cv = ctx.canvas
    cy = y - h * 0.5
    for side in (-1, 1):
        for k in range(4):
            ang = -0.6 + k * 0.5
            ex = x + side * (h * 0.3 + 0.08 * h * np.cos(ang))
            ey = cy + h * 0.1 + np.sin(ang) * h * 0.28
            cv.polyline([(x + side * h * 0.06, cy), (x + side * h * 0.22, cy - h * 0.12 + k * h * 0.06), (ex, ey)], (0.12, 0.1, 0.1), h * 0.035)
    cv.ellipse(x, cy + h * 0.06, h * 0.2 * cv.h / cv.w, h * 0.2, (0.14, 0.1, 0.1), 0.98)
    cv.circle(x, cy - h * 0.14, h * 0.12, (0.2, 0.14, 0.12), 0.98)
    for k in (-1, 0, 1):
        _eye(cv, x + k * h * 0.045 * cv.h / cv.w, cy - h * 0.16, h * 0.022)


def _draw_crab(ctx: RenderContext, obj, x, y, h, rng):
    cv = ctx.canvas
    light, base, dark = _colors(ctx, obj, (0.85, 0.25, 0.2))
    cy = y - h * 0.35
    cv.ellipse(x, cy, h * 0.3 * cv.h / cv.w, h * 0.2, base, 0.98, feather=1.0)
    for side in (-1, 1):
        for k in range(3):
            cv.polyline([(x + side * h * 0.2, cy + h * 0.05), (x + side * h * (0.36 + 0.06 * k), cy + h * 0.2 + k * h * 0.02), (x + side * h * (0.3 + 0.08 * k), y)], mix(base, dark, 0.2), h * 0.04)
        # claws
        cv.polyline([(x + side * h * 0.22, cy - h * 0.08), (x + side * h * 0.4, cy - h * 0.25)], base, h * 0.06)
        cv.ellipse(x + side * h * 0.44, cy - h * 0.3, h * 0.09 * cv.h / cv.w, h * 0.06, mix(base, light, 0.2), 0.98)
        cv.circle(x + side * h * 0.1, cy - h * 0.2, h * 0.05, base, 0.98)
        _eye(cv, x + side * h * 0.1, cy - h * 0.22, h * 0.025)


def _draw_jellyfish(ctx: RenderContext, obj, x, y, h, rng):
    cv = ctx.canvas
    light, base, dark = _colors(ctx, obj, (0.95, 0.55, 0.75))
    cy = y - h * 0.68
    cv.ellipse(x, cy, h * 0.26 * cv.h / cv.w, h * 0.22, base, 0.85, feather=1.5, mode="screen")
    glow(cv, x, cy, h * 0.4, base, 0.35, "screen")
    for k in range(6):
        tx = x + (k - 2.5) * h * 0.075 * cv.h / cv.w
        pts = [(tx, cy + h * 0.15), (tx + np.sin(k) * h * 0.04, cy + h * 0.35), (tx + np.sin(k + 1) * h * 0.03, cy + h * 0.55)]
        cv.polyline(pts, mix(base, light, 0.3), h * 0.022, opacity=0.7)


def _draw_dragon(ctx: RenderContext, obj, x, y, h, rng, phoenix: bool = False, griffin: bool = False) -> None:
    cv = ctx.canvas
    pal = ctx.palette
    light, base, dark = _colors(ctx, obj, (0.75, 0.2, 0.15) if not phoenix else (0.98, 0.55, 0.15))
    flying = "flying" in (set(obj.attributes) if obj is not None else set()) or True
    d = 1 if rng.random() < 0.5 else -1
    cy = y - h * 0.55
    # wings (large)
    for side in (-1, 1):
        wcol = mix(base, dark, 0.25) if not phoenix else mix(base, (1.0, 0.8, 0.2), 0.4)
        pts = [(x + d * h * 0.05, cy - h * 0.08), (x - d * h * 0.22, cy - h * 0.52), (x - d * h * 0.55, cy - h * 0.60),
               (x - d * h * 0.48, cy - h * 0.32), (x - d * h * 0.68, cy - h * 0.28), (x - d * h * 0.42, cy - h * 0.05),
               (x - d * h * 0.58, cy + h * 0.08), (x - d * h * 0.2, cy + h * 0.05)]
        if side < 0:
            pts = [(x + (p[0] - x) * 0.5, p[1]) for p in pts]
        cv.polygon(pts, wcol, 0.93, feather=1.2)
        for k in range(3):
            cv.line(x - d * h * 0.1, cy - h * 0.15, x - d * h * (0.45 + 0.06 * k), cy - h * (0.42 - 0.15 * k), dark, h * 0.018, opacity=0.5)
    # tail
    tpts = [(x - d * h * 0.15, cy + h * 0.08), (x - d * h * 0.42, cy + h * 0.22), (x - d * h * 0.58, cy + h * 0.1), (x - d * h * 0.72, cy + h * 0.2)]
    cv.polyline(tpts, base, h * 0.07, opacity=0.98)
    cv.polygon([(x - d * h * 0.72, cy + h * 0.2), (x - d * h * 0.86, cy + h * 0.12), (x - d * h * 0.82, cy + h * 0.26)], mix(base, light, 0.3), 0.95)
    # body
    cv.ellipse(x, cy, h * 0.24 * cv.h / cv.w, h * 0.16, base, 0.98, feather=1.0)
    cv.ellipse(x, cy + h * 0.06, h * 0.17 * cv.h / cv.w, h * 0.09, mix(base, (1, 1, 1), 0.35), 0.6, feather=2.0)
    # legs
    for k in (-1, 1):
        cv.polyline([(x + k * h * 0.1, cy + h * 0.12), (x + k * h * 0.14, cy + h * 0.28), (x + k * h * 0.1, cy + h * 0.34)], dark, h * 0.05)
        cv.polygon([(x + k * h * 0.1, cy + h * 0.34), (x + k * h * 0.14 + d * h * 0.03, cy + h * 0.38), (x + k * h * 0.08 + d * h * 0.03, cy + h * 0.38)], (0.95, 0.9, 0.75), 0.9)
    # neck + head
    nx, ny = x + d * h * 0.26, cy - h * 0.16
    cv.polyline([(x + d * h * 0.14, cy - h * 0.04), (nx, ny)], base, h * 0.09)
    cv.ellipse(nx + d * h * 0.06, ny - h * 0.02, h * 0.12 * cv.h / cv.w, h * 0.075, base, 0.98, feather=0.8)
    # snout
    cv.polygon([(nx + d * h * 0.14, ny - h * 0.05), (nx + d * h * 0.28, ny - h * 0.02), (nx + d * h * 0.14, ny + h * 0.04)], mix(base, light, 0.15), 0.97)
    # horns
    for k in (-1, 1):
        cv.polyline([(nx + d * h * 0.02, ny - h * 0.07), (nx - d * h * 0.05, ny - h * 0.16 - k * h * 0.02), (nx - d * h * 0.14, ny - h * 0.2 - k * h * 0.02)], (0.9, 0.85, 0.7), h * 0.025)
    # eye
    cv.circle(nx + d * h * 0.08, ny - h * 0.035, h * 0.02, (1.0, 0.85, 0.2), 0.98)
    cv.circle(nx + d * h * 0.08, ny - h * 0.035, h * 0.01, (0.1, 0.05, 0.05), 0.98)
    if phoenix:
        glow(cv, x, cy, h * 0.7, (1.0, 0.6, 0.2), 0.45, "screen")
        for _ in range(8):
            ang = rng.uniform(0, 2 * np.pi)
            rad = rng.uniform(0.3, 0.7) * h
            cv.circle(x + np.cos(ang) * rad, cy + np.sin(ang) * rad, h * 0.012, (1.0, 0.85, 0.4), 0.8, mode="screen")
    if "fire" in " ".join(obj.attributes if obj is not None else []) or True and not phoenix:
        # breath fire hint
        if rng.random() < 0.5:
            cv.polygon([(nx + d * h * 0.26, ny), (nx + d * h * 0.52, ny - h * 0.06), (nx + d * h * 0.46, ny + h * 0.04)], (1.0, 0.6, 0.2), 0.7, mode="screen", feather=2.0)


def draw_animal(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    """Dispatch an animal kind to its body plan."""
    kind = obj.kind if obj is not None else "cat"
    attrs = set(obj.attributes) if obj is not None else set()
    if "flying" in attrs and kind in ("cat", "dog", "rabbit", "pig"):
        pass
    if kind == "dragon":
        _draw_dragon(ctx, obj, x, y, h, rng)
    elif kind == "phoenix":
        _draw_dragon(ctx, obj, x, y, h, rng, phoenix=True)
    elif kind == "griffin":
        _draw_quadruped(ctx, obj, x, y, h, rng, "lion")
        for side in (-1, 1):
            wcol = mix(obj.color or (0.8, 0.65, 0.3), (1, 1, 1), 0.2)
            pts = [(x - h * 0.05, y - h * 0.72), (x - h * (0.45 + 0.1 * side), y - h * 1.15), (x - h * 0.2, y - h * 0.75)]
            cv = ctx.canvas
            cv.polygon(pts, wcol, 0.9, feather=1.0)
    elif kind in ("owl", "eagle", "bird", "penguin", "swan", "duck", "parrot", "flamingo", "peacock", "hummingbird"):
        _draw_bird(ctx, obj, x, y, h, rng, kind)
    elif kind in ("fish", "shark", "whale", "dolphin"):
        _draw_fish(ctx, obj, x, y, h, rng, kind)
    elif kind == "octopus":
        _draw_octopus(ctx, obj, x, y, h, rng)
    elif kind == "turtle":
        _draw_turtle(ctx, obj, x, y, h, rng)
    elif kind == "snake":
        _draw_snake(ctx, obj, x, y, h, rng)
    elif kind == "frog":
        _draw_frog(ctx, obj, x, y, h, rng)
    elif kind == "butterfly":
        _draw_butterfly(ctx, obj, x, y, h, rng)
    elif kind == "bee":
        _draw_bee(ctx, obj, x, y, h, rng)
    elif kind == "spider":
        _draw_spider(ctx, obj, x, y, h, rng)
    elif kind == "crab":
        _draw_crab(ctx, obj, x, y, h, rng)
    elif kind == "jellyfish":
        _draw_jellyfish(ctx, obj, x, y, h, rng)
    elif kind in ("dinosaur",):
        _draw_quadruped(ctx, obj, x, y, h, rng, "lion")
        # crude spikes on back
        cv = ctx.canvas
        for k in range(5):
            sx = x - h * 0.25 + k * h * 0.1
            cv.polygon([(sx, y - h * 0.74), (sx + h * 0.03, y - h * 0.86), (sx + h * 0.06, y - h * 0.74)], mix(obj.color or (0.3, 0.5, 0.25), (0, 0, 0), 0.25), 0.95)
    elif kind in ("snail",):
        cv = ctx.canvas
        cv.ellipse(x, y - h * 0.12, h * 0.3 * cv.h / cv.w, h * 0.12, (0.7, 0.55, 0.4), 0.98)
        cv.circle(x - h * 0.05 * cv.h / cv.w, y - h * 0.36, h * 0.22, (0.75, 0.55, 0.35), 0.98)
        cv.ellipse_stroke(x - h * 0.05 * cv.h / cv.w, y - h * 0.36, h * 0.14 * cv.h / cv.w, h * 0.14, (0.5, 0.35, 0.2), h * 0.03)
        for side in (-1, 1):
            cv.line(x + h * 0.24 * cv.h / cv.w, y - h * 0.18, x + h * 0.27 * cv.h / cv.w + side * h * 0.02, y - h * 0.32, (0.6, 0.45, 0.3), h * 0.02)
            cv.circle(x + h * 0.27 * cv.h / cv.w + side * h * 0.02, y - h * 0.33, h * 0.025, (0.15, 0.1, 0.1), 0.95)
    elif kind in ("scorpion",):
        cv = ctx.canvas
        light, base, dark = _colors(ctx, obj, (0.6, 0.4, 0.2))
        cv.ellipse(x, y - h * 0.3, h * 0.24 * cv.h / cv.w, h * 0.12, base, 0.98)
        pts = [(x - h * 0.2, y - h * 0.3), (x - h * 0.36, y - h * 0.45), (x - h * 0.3, y - h * 0.66), (x - h * 0.18, y - h * 0.74)]
        cv.polyline(pts, base, h * 0.06)
        cv.polygon([(x - h * 0.18, y - h * 0.74), (x - h * 0.08, y - h * 0.78), (x - h * 0.12, y - h * 0.66)], dark, 0.97)
        for side in (-1, 1):
            for k in range(3):
                cv.line(x + side * h * 0.1, y - h * 0.3, x + side * h * (0.25 + 0.05 * k), y - h * (0.15 + 0.06 * k), dark, h * 0.02)
            cv.line(x + h * 0.2 * cv.h / cv.w, y - h * 0.32, x + h * 0.34 * cv.h / cv.w, y - h * 0.4, base, h * 0.045)
    else:
        _draw_quadruped(ctx, obj, x, y, h, rng, kind)
