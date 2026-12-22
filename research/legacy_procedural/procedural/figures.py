"""Parametric human figure generator: full-body characters and portrait busts.

The figure is built from a simple skeleton with proportions, clothing, hair, facial
features and accessories.  It is a stylised illustration (not photorealistic): clean
vector shapes with palette-driven shading, adapted to the requested style (anime gets
larger eyes and vivid hair, photorealistic gets subtler features and softer shading).
"""

from __future__ import annotations

import numpy as np

from zero_image.procedural.util import (
    RenderContext,
    bezier,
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
from zero_image.rendering.color import NAMED_COLORS, RGB, adjust_hsv, mix, shade

_SKIN_TONES = [
    (0.98, 0.86, 0.78), (0.95, 0.80, 0.68), (0.90, 0.72, 0.58), (0.80, 0.60, 0.45),
    (0.66, 0.46, 0.32), (0.48, 0.32, 0.22), (0.36, 0.24, 0.17),
]
_HAIR_COLORS = [
    (0.10, 0.08, 0.07), (0.22, 0.14, 0.08), (0.42, 0.26, 0.12), (0.72, 0.52, 0.22),
    (0.86, 0.68, 0.34), (0.62, 0.18, 0.10), (0.78, 0.78, 0.80),
]
_ANIME_HAIR = [
    (0.95, 0.35, 0.55), (0.35, 0.55, 0.95), (0.55, 0.35, 0.85), (0.25, 0.75, 0.80),
    (0.98, 0.72, 0.25), (0.9, 0.9, 0.95), (0.15, 0.15, 0.2),
]
_IRIS = [(0.35, 0.22, 0.12), (0.25, 0.45, 0.70), (0.25, 0.55, 0.35), (0.55, 0.42, 0.2), (0.5, 0.5, 0.55), (0.45, 0.28, 0.65)]
_CLOTH_COLORS = [
    (0.72, 0.16, 0.18), (0.16, 0.32, 0.62), (0.18, 0.45, 0.30), (0.85, 0.65, 0.2),
    (0.42, 0.22, 0.55), (0.85, 0.45, 0.55), (0.2, 0.2, 0.24), (0.9, 0.9, 0.92), (0.55, 0.32, 0.18),
]


def _pick_skin(rng) -> RGB:
    return _SKIN_TONES[int(rng.integers(0, len(_SKIN_TONES)))]


def _pick_hair(rng, ctx: RenderContext, extra: dict) -> RGB:
    hc = extra.get("hair_color")
    if hc:
        hc = hc.lower()
        if hc in NAMED_COLORS:
            return NAMED_COLORS[hc]
    pool = _ANIME_HAIR if ctx.style == "anime" and rng.random() < 0.65 else _HAIR_COLORS
    return pool[int(rng.integers(0, len(pool)))]


def _pick_clothes(rng, ctx: RenderContext, obj) -> RGB:
    extra = obj.extra if obj is not None else {}
    cc = extra.get("clothing_color")
    if cc and cc in NAMED_COLORS:
        return NAMED_COLORS[cc]
    if obj is not None and obj.color is not None and obj.color_name not in (None, "skin") and not extra.get("clothing_color"):
        pass
    # prefer palette accents for visual harmony
    if rng.random() < 0.45:
        return ctx.palette.accent if rng.random() < 0.5 else ctx.palette.accent2
    return _CLOTH_COLORS[int(rng.integers(0, len(_CLOTH_COLORS)))]


def _tapered_limb(cv, pts, w0: float, w1: float, color: RGB, opacity: float = 0.98) -> None:
    """Draw a limb as a chain of rounded segments tapering from w0 to w1."""
    n = len(pts) - 1
    for i in range(n):
        t = i / max(1, n - 1)
        w = w0 + (w1 - w0) * t
        cv.polyline([pts[i], pts[i + 1]], color, w, opacity=opacity)
        cv.circle(pts[i + 1][0], pts[i + 1][1], w * 0.5, color, opacity)


# ----------------------------------------------------------------------- eyes
def _draw_eye(cv, ctx, cx: float, cy: float, rx: float, ry: float, iris_col: RGB, anime: bool, look: float = 0.0) -> None:
    """One eye centred at (cx, cy); rx relative to width, ry relative to height."""
    cv.ellipse(cx, cy, rx, ry, (0.97, 0.96, 0.95), 0.97, feather=0.5)
    # iris
    ir = ry * (0.78 if anime else 0.62)
    ix = cx + look * rx * 0.3
    cv.ellipse(ix, cy + ry * 0.05, ir * cv.h / cv.w * 1.0, ir, iris_col, 0.97, feather=0.4)
    if anime:
        cv.ellipse(ix, cy + ry * 0.18, ir * cv.h / cv.w * 0.7, ir * 0.55, mix(iris_col, (1, 1, 1), 0.35), 0.6, feather=0.5)
    # pupil
    cv.ellipse(ix, cy + ry * 0.03, ir * cv.h / cv.w * 0.42, ir * 0.46, (0.04, 0.04, 0.06), 0.98, feather=0.3)
    # catchlight
    cv.circle(ix - ir * 0.3, cy - ir * 0.35, max(0.002, ry * 0.16), (1.0, 1.0, 1.0), 0.95, mode="screen")
    # upper lid / lash line
    lid_y = cy - ry * (0.92 if anime else 0.8)
    cv.polyline([(cx - rx * 1.05, cy - ry * 0.25), (cx - rx * 0.5, lid_y), (cx + rx * 0.5, lid_y), (cx + rx * 1.05, cy - ry * 0.3)],
                (0.08, 0.06, 0.06), max(0.0025, ry * (0.28 if anime else 0.2)), opacity=0.95)
    if anime:
        # outer lash flick
        side = 1 if cx > cv.w / cv.h * 0.5 else -1
        cv.line(cx + rx * 1.0, cy - ry * 0.3, cx + rx * 1.35, cy - ry * 0.62, (0.08, 0.06, 0.06), max(0.002, ry * 0.16), opacity=0.9)
    # lower lid subtle
    cv.polyline([(cx - rx * 0.75, cy + ry * 0.92), (cx, cy + ry * 1.02), (cx + rx * 0.75, cy + ry * 0.92)],
                mix((0.4, 0.3, 0.3), (0.8, 0.7, 0.7), 0.5), max(0.0012, ry * 0.09), opacity=0.55)


def _draw_head_bust(ctx: RenderContext, x: float, cy: float, hh: float, skin: RGB, hair: RGB, cloth: RGB,
                    rng: np.random.Generator, obj, *, show_shoulders: bool = True, y_bottom: float = 1.0) -> None:
    """Draw a portrait head centred at (x, cy) with head height hh (fraction of canvas height)."""
    cv = ctx.canvas
    pal = ctx.palette
    anime = ctx.style == "anime"
    extra = obj.extra if obj is not None else {}
    attrs = set(obj.attributes) if obj is not None else set()
    lx = ctx.light_pos[0]
    from_left = lx < x

    hw = hh * 0.74 * cv.h / cv.w  # head half-width in x-normalised units
    hw_full = hw
    skin_hi, skin_lo = light_gradient(skin, pal, 0.28)
    if anime:
        skin_lo = mix(skin, pal.shadow, 0.22)
    hair_hi, hair_lo = light_gradient(hair, pal, 0.35)
    hair_dark = mix(shade(hair, 0.45), pal.shadow, 0.4)
    hair_hi = mix(hair_hi, (1, 1, 1), 0.15)
    cloth_hi, cloth_lo = light_gradient(cloth, pal, 0.25)

    long_hair = ("long_hair" in attrs) or (obj is not None and obj.extra.get("subtype") in ("woman", "girl", "princess", "queen", "witch", "sorceress", "bride", "dancer", "mermaid")) or rng.random() < 0.45
    if "short_hair" in attrs:
        long_hair = False

    # ---------------- back hair ----------------
    if long_hair:
        back = smooth_closed_blob(x, cy + hh * 0.28, hw_full * 1.28, hh * 0.78, n=24)
        m = poly_mask(cv, back, feather=1.2)
        mask_gradient(cv, m, hair_lo, hair_dark, 0.98)
        # hair falling on shoulders
        for side in (-1, 1):
            pts = [(x + side * hw_full * 0.9, cy - hh * 0.1), (x + side * hw_full * 1.35, cy + hh * 0.55),
                   (x + side * hw_full * 1.5, cy + hh * 1.1), (x + side * hw_full * 0.75, cy + hh * 1.15),
                   (x + side * hw_full * 0.62, cy + hh * 0.45)]
            cv.polygon(pts, mix(hair, hair_dark, 0.4), 0.97, feather=1.0)
    else:
        # short back hair cap
        back = smooth_closed_blob(x, cy - hh * 0.04, hw_full * 1.1, hh * 0.55, n=20)
        cv.polygon(back, mix(hair, hair_dark, 0.35), 0.97, feather=1.0)

    # ---------------- shoulders / torso ----------------
    if show_shoulders:
        sh_y = cy + hh * 0.62
        sh_w = hw_full * 2.35
        bottom = y_bottom
        pts = [(x - sh_w * 0.55, bottom), (x - sh_w * 0.92, sh_y + hh * 0.22), (x - sh_w * 0.70, sh_y + hh * 0.02),
               (x - sh_w * 0.28, sh_y - hh * 0.06), (x, sh_y + hh * 0.02), (x + sh_w * 0.28, sh_y - hh * 0.06),
               (x + sh_w * 0.70, sh_y + hh * 0.02), (x + sh_w * 0.92, sh_y + hh * 0.22), (x + sh_w * 0.55, bottom)]
        m = poly_mask(cv, pts, feather=1.2)
        mask_gradient_h(cv, m, cloth_hi if from_left else cloth_lo, cloth_lo if from_left else cloth_hi, 0.99)
        # collar / neckline
        if "wearing_dress" in attrs or "wearing_gown" in attrs or "wearing_robe" in attrs or "wearing_kimono" in attrs:
            vneck = [(x - hw_full * 0.5, sh_y + hh * 0.02), (x, sh_y + hh * 0.42), (x + hw_full * 0.5, sh_y + hh * 0.02)]
            cv.polygon(vneck, mix(skin, pal.shadow, 0.1), 0.95, feather=0.8)
            cv.polyline(vneck, cloth_lo, hh * 0.03, opacity=0.8)
        elif "wearing_suit" in attrs or "wearing_tuxedo" in attrs:
            cv.polygon([(x - hw_full * 0.32, sh_y - hh * 0.02), (x, sh_y + hh * 0.35), (x + hw_full * 0.32, sh_y - hh * 0.02)], (0.95, 0.95, 0.96), 0.95)
            cv.polygon([(x - hw_full * 0.07, sh_y + hh * 0.06), (x + hw_full * 0.07, sh_y + hh * 0.06), (x, sh_y + hh * 0.32)], cloth_lo, 0.95)
        else:
            # crew neck shadow
            cv.ellipse(x, sh_y + hh * 0.03, hw_full * 0.42, hh * 0.12, cloth_lo, 0.7, feather=1.0)
        # clothing highlights
        cv.polyline([(x - sh_w * 0.62, sh_y + hh * 0.22), (x - sh_w * 0.45, bottom)], cloth_hi, hh * 0.05, opacity=0.3)

    # ---------------- neck ----------------
    neck_w = hw_full * 0.42
    neck_top = cy + hh * 0.34
    neck_bot = cy + hh * 0.68
    nm = poly_mask(cv, [(x - neck_w, neck_top), (x + neck_w, neck_top), (x + neck_w * 1.15, neck_bot), (x - neck_w * 1.15, neck_bot)], feather=1.0)
    mask_gradient_h(cv, nm, mix(skin, skin_lo, 0.35) if from_left else mix(skin, skin_lo, 0.55),
                    mix(skin, skin_lo, 0.55) if from_left else mix(skin, skin_lo, 0.35), 0.98)
    # chin shadow on neck
    cv.ellipse(x, neck_top + hh * 0.04, neck_w * 1.1, hh * 0.08, mix(skin, pal.shadow, 0.45), 0.55, feather=1.5)

    # ---------------- ears ----------------
    for side in (-1, 1):
        ex = x + side * hw_full * 0.98
        cv.ellipse(ex, cy + hh * 0.06, hw_full * 0.13, hh * 0.11, mix(skin, skin_lo, 0.3), 0.97, feather=0.7)

    # ---------------- face shape ----------------
    # egg-shaped face: wider at temples, tapered jaw
    face_pts = []
    n = 36
    for i in range(n):
        a = 2 * np.pi * i / n
        # radius modulation: narrower jaw at bottom (sin(a)>0 is down)
        taper = 1.0 - 0.22 * max(0.0, np.sin(a)) ** 1.5
        px = x + np.cos(a) * hw_full * taper
        py = cy + np.sin(a) * hh * 0.5 * (1.0 + 0.02 * np.cos(a))
        face_pts.append((px, py))
    fm = poly_mask(cv, face_pts, feather=1.0)
    # base skin gradient (lit side vs shadow side) + vertical warmth
    skin_mid = mix(skin_hi, skin_lo, 0.35)
    if from_left:
        mask_gradient_h(cv, fm, skin_hi, skin_mid, 0.99)
    else:
        mask_gradient_h(cv, fm, skin_mid, skin_hi, 0.99)
    # soft cheek/jaw shadow on the side away from light
    sh_side = -1 if from_left else 1
    shm = radial_mask(cv, x + sh_side * hw_full * 0.55, cy + hh * 0.12, hw_full * 0.55, hh * 0.42, power=1.5) * fm
    cv.paint_mask(shm.astype(np.float32), mix(skin, pal.shadow, 0.42), 0.35 if not anime else 0.22, "normal")
    # forehead highlight
    hl = radial_mask(cv, x + (hw_full * 0.22 if from_left else -hw_full * 0.22), cy - hh * 0.2, hw_full * 0.42, hh * 0.22, power=1.6) * fm
    cv.paint_mask(hl.astype(np.float32), mix(skin, (1, 1, 1), 0.35), 0.3, "softlight")
    # chin contour
    if not anime:
        cv.polyline([(x - hw_full * 0.3, cy + hh * 0.42), (x, cy + hh * 0.5), (x + hw_full * 0.3, cy + hh * 0.42)],
                    mix(skin, pal.shadow, 0.4), hh * 0.012, opacity=0.35)

    # ---------------- facial features ----------------
    eye_y = cy + hh * 0.02
    eye_dx = hw_full * (0.40 if not anime else 0.40)
    eye_rx = hw_full * (0.20 if not anime else 0.24)
    eye_ry = hh * (0.085 if not anime else 0.135)
    iris_col = _IRIS[int(rng.integers(0, len(_IRIS)))]
    if anime and rng.random() < 0.5:
        iris_col = rng.choice(np.array([(0.2, 0.55, 0.95), (0.75, 0.25, 0.85), (0.95, 0.3, 0.35), (0.2, 0.75, 0.5)], dtype=np.float32))
        iris_col = tuple(float(c) for c in iris_col)
    look = 0.0
    if obj is not None and "looking" in attrs:
        look = 0.0
    for side in (-1, 1):
        _draw_eye(cv, ctx, x + side * eye_dx, eye_y, eye_rx, eye_ry, iris_col, anime, look)
    # eyebrows
    brow_col = mix(hair, (0.1, 0.08, 0.08), 0.35)
    for side in (-1, 1):
        bx = x + side * eye_dx
        by = eye_y - eye_ry * (2.1 if not anime else 1.7)
        pts = [(bx - side * eye_rx * 0.95, by + eye_ry * 0.18), (bx, by - eye_ry * 0.25), (bx + side * eye_rx * 1.0, by + eye_ry * 0.05)]
        cv.polyline(pts, brow_col, max(0.003, hh * (0.022 if not anime else 0.028)), opacity=0.85)
    # nose
    nose_col = mix(skin, pal.shadow, 0.5)
    if anime:
        cv.polyline([(x + hw_full * 0.03, cy + hh * 0.10), (x + hw_full * 0.06, cy + hh * 0.17), (x + hw_full * 0.0, cy + hh * 0.19)],
                    nose_col, max(0.002, hh * 0.012), opacity=0.55)
    else:
        # bridge highlight + side shadow
        cv.polyline([(x - hw_full * 0.02, eye_y + hh * 0.04), (x - hw_full * 0.05, cy + hh * 0.19)], mix(skin, (1, 1, 1), 0.3), hh * 0.02, opacity=0.4)
        cv.polyline([(x + hw_full * 0.05, eye_y + hh * 0.05), (x + hw_full * 0.09, cy + hh * 0.21), (x + hw_full * 0.01, cy + hh * 0.24)],
                    nose_col, max(0.002, hh * 0.015), opacity=0.5)
        cv.ellipse(x, cy + hh * 0.225, hw_full * 0.11, hh * 0.035, nose_col, 0.3, feather=1.0)
    # lips
    lip_y = cy + hh * 0.335
    lip_w = hw_full * (0.28 if not anime else 0.22)
    lip_col = mix(skin, (0.78, 0.25, 0.28), 0.55 if not anime else 0.5)
    upper = [(x - lip_w, lip_y), (x - lip_w * 0.4, lip_y - hh * 0.035), (x, lip_y - hh * 0.02), (x + lip_w * 0.4, lip_y - hh * 0.035), (x + lip_w, lip_y),
             (x, lip_y + hh * 0.012)]
    cv.polygon(upper, mix(lip_col, (0.45, 0.12, 0.15), 0.3), 0.9, feather=0.7)
    lower = [(x - lip_w * 0.85, lip_y + hh * 0.005), (x, lip_y + hh * 0.01), (x + lip_w * 0.85, lip_y + hh * 0.005),
             (x + lip_w * 0.4, lip_y + hh * 0.055), (x, lip_y + hh * 0.07), (x - lip_w * 0.4, lip_y + hh * 0.055)]
    cv.polygon(lower, lip_col, 0.88, feather=0.7)
    cv.polyline([(x - lip_w * 0.7, lip_y + hh * 0.018), (x + lip_w * 0.7, lip_y + hh * 0.018)], mix(lip_col, (0.3, 0.08, 0.1), 0.5), hh * 0.01, opacity=0.6)
    if "smiling" in attrs:
        cv.polyline([(x - lip_w * 1.15, lip_y - hh * 0.01), (x - lip_w * 0.9, lip_y + hh * 0.045)], mix(skin, pal.shadow, 0.5), hh * 0.012, opacity=0.5)
        cv.polyline([(x + lip_w * 1.15, lip_y - hh * 0.01), (x + lip_w * 0.9, lip_y + hh * 0.045)], mix(skin, pal.shadow, 0.5), hh * 0.012, opacity=0.5)
    # blush
    if anime or ctx.style in ("pastel", "watercolor"):
        for side in (-1, 1):
            cv.ellipse(x + side * hw_full * 0.58, cy + hh * 0.2, hw_full * 0.22, hh * 0.07, (1.0, 0.55, 0.55), 0.22, feather=2.0)
    # beard
    if "beard" in attrs or "fur" in attrs:
        beard = [(x - hw_full * 0.85, cy + hh * 0.18), (x - hw_full * 0.6, cy + hh * 0.52), (x, cy + hh * 0.66),
                 (x + hw_full * 0.6, cy + hh * 0.52), (x + hw_full * 0.85, cy + hh * 0.18), (x + hw_full * 0.55, cy + hh * 0.36),
                 (x, cy + hh * 0.30), (x - hw_full * 0.55, cy + hh * 0.36)]
        cv.polygon(beard, hair, 0.85, feather=1.5)

    # ---------------- front hair ----------------
    # cap over the top of the head
    cap_pts = []
    for i in range(25):
        a = np.pi + i * np.pi / 24  # top half arc
        r = 1.0 + 0.08 * np.sin(a * 3 + 1.0)
        cap_pts.append((x + np.cos(a) * hw_full * 1.16 * r, cy - hh * 0.02 + np.sin(a) * hh * 0.62 * r))
    cap_pts += [(x + hw_full * 1.16, cy - hh * 0.05), (x + hw_full * 0.95, cy - hh * 0.28), (x + hw_full * 0.3, cy - hh * 0.34),
                (x - hw_full * 0.3, cy - hh * 0.34), (x - hw_full * 0.95, cy - hh * 0.28), (x - hw_full * 1.16, cy - hh * 0.05)]
    cm = poly_mask(cv, cap_pts, feather=1.0)
    mask_gradient_h(cv, cm, hair_hi if from_left else hair_lo, hair_lo if from_left else hair_hi, 0.98)
    # fringe/bangs
    if rng.random() < 0.8:
        n_strands = int(rng.integers(3, 6))
        for i in range(n_strands):
            t = (i + 0.5) / n_strands
            bx0 = x - hw_full * 0.82 + t * hw_full * 1.64
            bw = hw_full * rng.uniform(0.24, 0.42)
            bl = hh * rng.uniform(0.12, 0.34)
            tip = (bx0 + rng.uniform(-0.35, 0.35) * bw, cy - hh * 0.16 + bl)
            pts = [(bx0 - bw, cy - hh * 0.5), (bx0 + bw, cy - hh * 0.5), (bx0 + bw * 0.7, cy - hh * 0.18),
                   tip, (bx0 - bw * 0.7, cy - hh * 0.16)]
            col = mix(hair, hair_hi if (i % 2 == 0) else hair_dark, 0.35)
            cv.polygon(pts, col, 0.96, feather=0.9)
    # side locks
    for side in (-1, 1):
        pts = [(x + side * hw_full * 1.05, cy - hh * 0.35), (x + side * hw_full * 1.25, cy + hh * 0.05),
               (x + side * hw_full * 1.05, cy + hh * (0.55 if long_hair else 0.28)), (x + side * hw_full * 0.92, cy - hh * 0.05)]
        cv.polygon(pts, mix(hair, hair_dark, 0.25), 0.95, feather=1.0)
    # hair shine band
    shine = smooth_closed_blob(x - hw_full * (0.2 if from_left else -0.2), cy - hh * 0.34, hw_full * 0.55, hh * 0.06, n=14)
    cv.polygon(shine, hair_hi, 0.45, mode="screen", feather=1.5)

    # ---------------- accessories ----------------
    if "glasses" in attrs or "wearing_glasses" in attrs or "wearing_sunglasses" in attrs:
        for side in (-1, 1):
            cv.ellipse_stroke(x + side * eye_dx, eye_y, eye_rx * 1.45, eye_ry * 1.55, (0.1, 0.1, 0.12), hh * 0.02)
        cv.line(x - eye_dx + eye_rx * 1.4, eye_y, x + eye_dx - eye_rx * 1.4, eye_y, (0.1, 0.1, 0.12), hh * 0.018)
    if "wearing_crown" in attrs or "crown" in attrs or "tiara" in attrs:
        cw = hw_full * 0.9
        base_y = cy - hh * 0.46
        pts = [(x - cw, base_y + hh * 0.08), (x - cw, base_y - hh * 0.1), (x - cw * 0.55, base_y - hh * 0.02),
               (x - cw * 0.3, base_y - hh * 0.2), (x, base_y - hh * 0.05), (x + cw * 0.3, base_y - hh * 0.2),
               (x + cw * 0.55, base_y - hh * 0.02), (x + cw, base_y - hh * 0.1), (x + cw, base_y + hh * 0.08)]
        cv.polygon(pts, (0.95, 0.78, 0.25), 0.97, feather=0.7)
        cv.rect(x - cw, base_y + hh * 0.05, x + cw, base_y + hh * 0.09, (0.78, 0.58, 0.15), 0.95)
        cv.circle(x, base_y, hh * 0.035, (0.85, 0.15, 0.2), 0.95)
    if "wearing_hat" in attrs or "hat" in attrs or "helmet" in attrs:
        if "wizard" in str(extra.get("subtype", "")) or "wearing_hat" in attrs or "hat" in attrs:
            hat_col = mix(cloth, (0.25, 0.2, 0.35), 0.5) if rng.random() < 0.5 else cloth
            brim_y = cy - hh * 0.34
            cv.ellipse(x, brim_y, hw_full * 1.9, hh * 0.09, hat_col, 0.98, feather=0.8)
            cone = [(x - hw_full * 0.95, brim_y), (x - hw_full * 0.3, brim_y - hh * 0.55), (x + hw_full * 0.5, brim_y - hh * 0.95),
                    (x + hw_full * 0.35, brim_y - hh * 0.4), (x + hw_full * 0.95, brim_y)]
            cv.polygon(cone, hat_col, 0.98, feather=0.8)
            cv.rect(x - hw_full * 0.9, brim_y - hh * 0.05, x + hw_full * 0.9, brim_y + hh * 0.005, mix(hat_col, (0.1, 0.1, 0.1), 0.4), 0.9)
    if "halo" in attrs:
        cv.ellipse_stroke(x, cy - hh * 0.72, hw_full * 0.7, hh * 0.09, (1.0, 0.92, 0.5), hh * 0.04)
        glow(cv, x, cy - hh * 0.72, 0.2, (1.0, 0.92, 0.5), 0.5, "screen")
    if "horns" in attrs:
        for side in (-1, 1):
            pts = [(x + side * hw_full * 0.5, cy - hh * 0.42), (x + side * hw_full * 0.85, cy - hh * 0.62), (x + side * hw_full * 1.0, cy - hh * 0.82)]
            cv.polyline(pts, (0.25, 0.1, 0.1), hh * 0.06)
    if "pointed_ears" in attrs:
        for side in (-1, 1):
            cv.polygon([(x + side * hw_full * 0.92, cy - hh * 0.02), (x + side * hw_full * 1.45, cy - hh * 0.24), (x + side * hw_full * 1.02, cy + hh * 0.14)], skin, 0.98, feather=0.7)
    # rim light along the hair edge
    if not anime:
        rim_x = x + (hw_full * 1.05 if from_left else -hw_full * 1.05)
        cv.ellipse_stroke(x, cy - hh * 0.12, hw_full * 1.12, hh * 0.55, mix(pal.light, (1, 1, 1), 0.3), hh * 0.025, opacity=0.28)


# ------------------------------------------------------------------- full body
def _draw_wings(cv, ctx, x: float, y: float, s: float, col: RGB, side: int, feather: bool = True) -> None:
    pts = [(x + side * s * 0.1, y), (x + side * s * 0.55, y - s * 0.55), (x + side * s * 1.05, y - s * 0.62),
           (x + side * s * 0.95, y - s * 0.25), (x + side * s * 1.15, y - s * 0.15), (x + side * s * 0.85, y + s * 0.05),
           (x + side * s * 0.95, y + s * 0.22), (x + side * s * 0.5, y + s * 0.25), (x + side * s * 0.15, y + s * 0.2)]
    cv.polygon(pts, col, 0.92, feather=1.2)
    if feather:
        for k in range(3):
            cv.line(x + side * s * 0.25, y - s * 0.05, x + side * s * (0.75 + 0.1 * k), y - s * (0.4 - 0.18 * k),
                    mix(col, (0, 0, 0), 0.25), s * 0.03, opacity=0.5)


def _draw_sword(cv, ctx, x: float, y: float, h: float, rng, angle: float = -0.3) -> None:
    L = h * 0.9
    dx, dy = np.cos(angle) * L, np.sin(angle) * L
    # blade
    cv.polygon([(x - h * 0.025, y), (x + h * 0.025, y), (x + dx + h * 0.02, y + dy), (x + dx - h * 0.02, y + dy)], (0.82, 0.85, 0.9), 0.98, feather=0.6)
    cv.line(x, y, x + dx, y + dy, (1, 1, 1), h * 0.012, opacity=0.6)
    # guard
    cv.polyline([(x - h * 0.09, y - h * 0.01), (x + h * 0.09, y - h * 0.01)], (0.75, 0.6, 0.2), h * 0.03)
    cv.line(x, y, x - dx * 0.18, y - dy * 0.18, (0.35, 0.22, 0.12), h * 0.03)


def _draw_staff(cv, ctx, x: float, y: float, h: float, glowing: bool = True) -> None:
    cv.line(x, y + h * 0.6, x, y - h * 0.6, (0.4, 0.28, 0.16), h * 0.035)
    cv.circle(x, y - h * 0.68, h * 0.07, (0.6, 0.9, 1.0) if glowing else (0.7, 0.6, 0.4), 0.98)
    if glowing:
        glow(cv, x, y - h * 0.68, h * 0.35, ctx.palette.accent2, 0.7, "screen")


def _draw_lantern(cv, ctx, x: float, y: float, h: float, col: RGB) -> None:
    cv.line(x, y - h * 0.12, x, y - h * 0.04, (0.2, 0.18, 0.15), h * 0.02)
    cv.rounded_rect(x - h * 0.08, y - h * 0.04, x + h * 0.08, y + h * 0.16, h * 0.03, (0.2, 0.18, 0.15), 0.95)
    cv.ellipse(x, y + h * 0.06, h * 0.055, h * 0.075, col, 0.98, mode="normal")
    glow(cv, x, y + h * 0.06, h * 0.5, col, 0.65, "screen")


def draw_person(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator, bust: bool = False) -> None:
    """Draw a figure. bust=True → portrait bust (x,y = centre/bottom), else full body (x, feet y, height h)."""
    cv = ctx.canvas
    pal = ctx.palette
    extra = obj.extra if obj is not None else {}
    attrs = set(obj.attributes) if obj is not None else set()
    subtype = (extra.get("subtype") or "person").lower()
    anime = ctx.style == "anime"

    if subtype in ("robot", "android", "cyborg"):
        _draw_robot(ctx, obj, x, y, h, rng, bust)
        return
    if subtype in ("ghost",):
        _draw_ghost(ctx, obj, x, y, h, rng)
        return

    female = subtype in ("woman", "girl", "princess", "queen", "witch", "sorceress", "fairy", "bride", "dancer", "singer", "businesswoman", "valkyrie", "mermaid", "nun", "model", "artist", "teacher", "student")
    child = subtype in ("child", "girl", "boy")
    skin = _pick_skin(rng)
    if "pale" in attrs:
        skin = _SKIN_TONES[0]
    hair = _pick_hair(rng, ctx, extra)
    cloth = _pick_clothes(rng, ctx, obj)
    armor = ("armor" in attrs) or subtype in ("knight", "warrior", "paladin", "samurai", "soldier", "viking", "gladiator", "valkyrie")
    if armor:
        cloth = mix((0.62, 0.65, 0.72), pal.accent, 0.2)

    if bust:
        cy = y
        hh = h
        # shoulders backdrop shadow
        soft_shadow(cv, x, cy + hh * 1.05, hh * 1.3, hh * 0.25, 0.25, pal.shadow)
        _draw_head_bust(ctx, x, cy, hh, skin, hair, cloth, rng, obj, show_shoulders=True, y_bottom=1.05)
        return

    # ------------------------------------------------------------ full body
    skin_hi, skin_lo = light_gradient(skin, pal, 0.25)
    cloth_hi, cloth_lo = light_gradient(cloth, pal, 0.25)
    hair_dark = mix(shade(hair, 0.5), pal.shadow, 0.35)
    hair_hi, _ = light_gradient(hair, pal, 0.35)
    lx = ctx.light_pos[0]
    from_left = lx < x

    soft_shadow(cv, x, y + h * 0.005, h * 0.26, h * 0.035, 0.42 * (1 - 0.4 * pal.darkness), pal.shadow)

    head_h = h * (0.19 if child else 0.145)
    head_cy = y - h + head_h * 0.52
    neck_y = y - h + head_h * 1.02
    shoulder_y = y - h + head_h * 1.32
    sh_w = h * (0.21 if female else 0.245) * (0.85 if child else 1.0)
    waist_y = y - h * 0.56
    hip_y = y - h * 0.47
    waist_w = sh_w * (0.62 if female else 0.78)
    hip_w = sh_w * (0.86 if female else 0.74)
    flying = "flying" in attrs or subtype in ("angel", "fairy", "valkyrie", "genie", "ghost")
    sitting = "sitting" in attrs
    walking = "walking" in attrs or "running" in attrs
    pose_off = 0.0

    # ---- back accessories: wings, cape, hair back ----
    if "wings" in attrs:
        wcol = (0.96, 0.96, 0.98) if subtype in ("angel", "valkyrie") else mix(pal.accent2, (1, 1, 1), 0.4)
        for side in (-1, 1):
            _draw_wings(cv, ctx, x + side * sh_w * 0.1, shoulder_y + h * 0.06, h * 0.30, wcol, side)
    if "cape" in attrs or "cloak" in attrs or "wearing_cape" in attrs or "wearing_cloak" in attrs or subtype in ("vampire", "superhero", "king", "prince", "ranger", "adventurer"):
        cape_col = mix(cloth, pal.shadow, 0.35)
        pts = [(x - sh_w * 1.02, shoulder_y + h * 0.02), (x + sh_w * 1.02, shoulder_y + h * 0.02),
               (x + sh_w * (1.45 if not flying else 1.9), y - h * (0.12 if not flying else 0.28)),
               (x + sh_w * 0.6, y - h * (0.16 if not flying else 0.32)), (x - sh_w * 0.6, y - h * (0.16 if not flying else 0.32)),
               (x - sh_w * (1.45 if not flying else 1.9), y - h * (0.12 if not flying else 0.28))]
        cv.polygon(pts, cape_col, 0.96, feather=1.2)

    long_hair = ("long_hair" in attrs) or female or rng.random() < 0.25
    if "short_hair" in attrs:
        long_hair = False
    if long_hair:
        back = smooth_closed_blob(x, head_cy + head_h * 0.25, head_h * 0.62 * cv.h / cv.w, head_h * 0.72, n=20)
        cv.polygon(back, hair_dark, 0.97, feather=1.0)
        for side in (-1, 1):
            pts = [(x + side * head_h * 0.4 * cv.h / cv.w, head_cy), (x + side * head_h * 0.72 * cv.h / cv.w, shoulder_y + h * 0.1),
                   (x + side * head_h * 0.6 * cv.h / cv.w, waist_y + h * 0.06), (x + side * head_h * 0.3 * cv.h / cv.w, waist_y)]
            cv.polygon(pts, mix(hair, hair_dark, 0.35), 0.96, feather=1.0)

    # ---- legs ----
    leg_top = hip_y
    if sitting:
        # seated: thighs forward (horizontal-ish), shins down
        for side in (-1, 1):
            hx = x + side * hip_w * 0.55
            knee = (hx + side * h * 0.03, hip_y + h * 0.05)
            foot = (knee[0] + h * 0.02, y - h * 0.04)
            _tapered_limb(cv, [(hx, leg_top), knee, foot], h * 0.085, h * 0.055, mix(cloth_lo, skin_lo, 0.25))
            cv.ellipse(foot[0] + side * h * 0.015, foot[1] + h * 0.015, h * 0.055 * cv.h / cv.w, h * 0.028, mix((0.15, 0.12, 0.1), cloth, 0.2), 0.95)
    else:
        # trousers/skin depending on clothing
        bare_legs = any(k in attrs for k in ("wearing_dress", "wearing_gown", "wearing_kimono")) or subtype in ("mermaid",)
        leg_col = cloth if not bare_legs else skin
        leg_col_lo = cloth_lo if not bare_legs else skin_lo
        for side in (-1, 1):
            hx = x + side * hip_w * 0.5
            spread = h * (0.035 if walking else 0.02)
            if walking and side > 0:
                knee = (hx + spread * 1.4, (leg_top + y) * 0.5 - h * 0.02)
                foot = (hx + spread * 2.2, y - h * 0.012)
            elif walking and side < 0:
                knee = (hx - spread * 0.6, (leg_top + y) * 0.5)
                foot = (hx - spread * 1.2, y - h * 0.004)
            else:
                knee = (hx + side * spread * 0.4, (leg_top + y) * 0.5)
                foot = (hx + side * spread * 0.7, y - h * 0.004)
            col = leg_col if side * (1 if from_left else -1) >= 0 else mix(leg_col, leg_col_lo, 0.4)
            _tapered_limb(cv, [(hx, leg_top), knee, foot], h * 0.088, h * 0.05, col)
            # boot/shoe
            shoe = mix((0.12, 0.10, 0.09), cloth, 0.25) if not bare_legs else mix(skin, pal.shadow, 0.35)
            cv.ellipse(foot[0] + (h * 0.018 if side > 0 else -h * 0.018), foot[1] + h * 0.012, h * 0.055 * cv.h / cv.w, h * 0.028, shoe, 0.96, feather=0.7)

    # ---- dress / skirt ----
    wearing_dress = any(k in attrs for k in ("wearing_dress", "wearing_gown", "wearing_robe", "wearing_kimono", "wearing_tunic")) or subtype in ("princess", "queen", "bride", "dancer", "fairy", "witch", "sorceress", "wizard", "mage", "monk", "nun", "priest", "druid", "necromancer", "bard", "valkyrie", "mermaid")
    if wearing_dress:
        hem_y = y - h * (0.02 if not child else 0.03)
        if subtype == "mermaid":
            hem_y = y
        flare = sh_w * (1.3 if subtype not in ("monk", "nun") else 1.05)
        pts = [(x - sh_w * 0.95, shoulder_y + h * 0.02), (x + sh_w * 0.95, shoulder_y + h * 0.02), (x + waist_w, waist_y),
               (x + flare, hem_y - h * 0.01), (x + flare * 0.5, hem_y + h * 0.01), (x - flare * 0.5, hem_y + h * 0.01),
               (x - flare, hem_y - h * 0.01), (x - waist_w, waist_y)]
        m = poly_mask(cv, pts, feather=1.0)
        mask_gradient_h(cv, m, cloth_hi if from_left else cloth_lo, cloth_lo if from_left else cloth_hi, 0.99)
        # folds
        for k in range(4):
            fx = x - flare * 0.7 + k * (flare * 1.4 / 3)
            cv.line(x + (fx - x) * 0.3, waist_y + h * 0.02, fx, hem_y - h * 0.01, cloth_lo, h * 0.012, opacity=0.4)
        if subtype == "mermaid":
            # tail fin
            cv.polygon([(x - sh_w * 0.5, y - h * 0.05), (x, y), (x + sh_w * 0.5, y - h * 0.05), (x, y - h * 0.1)], mix(pal.accent2, (0.3, 0.8, 0.85), 0.4), 0.95)

    # ---- torso ----
    if not wearing_dress:
        torso_pts = [(x - sh_w, shoulder_y), (x - sh_w * 0.98, shoulder_y + h * 0.05), (x - waist_w, waist_y),
                     (x - hip_w, hip_y), (x, hip_y + h * 0.02), (x + hip_w, hip_y), (x + waist_w, waist_y),
                     (x + sh_w * 0.98, shoulder_y + h * 0.05), (x + sh_w, shoulder_y)]
        m = poly_mask(cv, torso_pts, feather=1.0)
        mask_gradient_h(cv, m, cloth_hi if from_left else cloth_lo, cloth_lo if from_left else cloth_hi, 0.99)
        if armor:
            # chest plate
            cv.polygon([(x - sh_w * 0.8, shoulder_y + h * 0.03), (x, shoulder_y + h * 0.10), (x + sh_w * 0.8, shoulder_y + h * 0.03),
                        (x + sh_w * 0.6, waist_y - h * 0.02), (x, waist_y + h * 0.02), (x - sh_w * 0.6, waist_y - h * 0.02)],
                       mix(cloth, (0.9, 0.92, 0.98), 0.35), 0.7, feather=1.0)
            # belt
            cv.rect(x - waist_w * 1.05, waist_y - h * 0.015, x + waist_w * 1.05, waist_y + h * 0.015, mix((0.45, 0.32, 0.15), pal.shadow, 0.2), 0.95)
    else:
        # bodice highlight
        cv.polyline([(x - sh_w * 0.55, shoulder_y + h * 0.04), (x - waist_w * 0.7, waist_y)], cloth_hi, h * 0.03, opacity=0.35)

    # ---- arms ----
    arm_col = cloth if not any(k in attrs for k in ("wearing_dress", "wearing_gown", "wearing_kimono", "wearing_robe")) or armor else skin
    arm_col_lo = mix(arm_col, pal.shadow, 0.35)
    for side in (-1, 1):
        sx = x + side * sh_w * 0.95
        sy = shoulder_y + h * 0.03
        if flying:
            elbow = (sx + side * h * 0.07, sy - h * 0.02)
            hand = (sx + side * h * 0.16, sy - h * 0.08)
        elif walking:
            elbow = (sx + side * h * 0.05, sy + h * 0.13)
            hand = (sx + side * h * (0.10 if side > 0 else -0.02), sy + h * 0.25)
        else:
            elbow = (sx + side * h * 0.035, sy + h * 0.135)
            hand = (sx + side * h * 0.03, sy + h * 0.255)
        col = arm_col if side * (1 if from_left else -1) >= 0 else arm_col_lo
        _tapered_limb(cv, [(sx, sy), elbow, hand], h * 0.062, h * 0.045, col)
        # hand
        cv.circle(hand[0], hand[1], h * 0.026, skin if arm_col is cloth else mix(skin, skin_lo, 0.3), 0.98)
        if armor and "pauldron" not in attrs:
            cv.ellipse(sx, sy, h * 0.05 * cv.h / cv.w, h * 0.045, mix(cloth, (0.9, 0.92, 0.98), 0.4), 0.95, feather=0.8)

    # ---- held / worn items ----
    holding = str(extra.get("holding", "")).lower()
    if "sword" in holding or "wearing_sword" in attrs or subtype in ("knight", "warrior", "samurai", "paladin", "gladiator", "viking"):
        _draw_sword(cv, ctx, x + sh_w * 1.05, shoulder_y + h * 0.26, h * 0.36, rng, angle=-0.25)
    if "staff" in holding or "wand" in holding or subtype in ("wizard", "witch", "sorcerer", "sorceress", "mage", "druid", "necromancer"):
        _draw_staff(cv, ctx, x + sh_w * 1.08, shoulder_y + h * 0.25, h * 0.36, glowing=True)
    if "lantern" in holding or "lamp" in holding:
        _draw_lantern(cv, ctx, x + sh_w * 1.08, shoulder_y + h * 0.22, h * 0.25, (1.0, 0.82, 0.45))
    if "shield" in holding:
        cv.ellipse(x - sh_w * 1.02, shoulder_y + h * 0.18, h * 0.085 * cv.h / cv.w, h * 0.105, mix(cloth, (0.8, 0.82, 0.88), 0.3), 0.97)
        cv.ellipse_stroke(x - sh_w * 1.02, shoulder_y + h * 0.18, h * 0.085 * cv.h / cv.w, h * 0.105, (0.8, 0.68, 0.3), h * 0.018)

    # ---- neck + head ----
    neck_w = head_h * 0.2 * cv.h / cv.w
    cv.rect(x - neck_w, neck_y - head_h * 0.1, x + neck_w, neck_y + head_h * 0.25, mix(skin, skin_lo, 0.25), 0.98)
    # draw head at reduced detail (reuse bust head without shoulders)
    _draw_small_head(ctx, x, head_cy, head_h, skin, hair, rng, obj, long_hair, anime, from_left)

    # rim light
    cv.polyline([(x + (sh_w if from_left else -sh_w), shoulder_y + h * 0.01), (x + (sh_w * 0.6 if from_left else -sh_w * 0.6), waist_y)],
                mix(pal.light, (1, 1, 1), 0.2), h * 0.012, opacity=0.35)


def _draw_small_head(ctx: RenderContext, x: float, cy: float, hh: float, skin: RGB, hair: RGB,
                     rng: np.random.Generator, obj, long_hair: bool, anime: bool, from_left: bool) -> None:
    cv = ctx.canvas
    pal = ctx.palette
    hw = hh * 0.74 * cv.h / cv.w
    skin_hi, skin_lo = light_gradient(skin, pal, 0.25)
    hair_dark = mix(shade(hair, 0.5), pal.shadow, 0.35)
    hair_hi, _ = light_gradient(hair, pal, 0.35)
    # face
    cv.ellipse(x, cy, hw, hh * 0.5, skin, 0.99, feather=0.8)
    # simple shading
    shm = radial_mask(cv, x + (-hw * 0.5 if from_left else hw * 0.5), cy + hh * 0.1, hw * 0.6, hh * 0.42, power=1.5)
    cv.paint_mask(shm.astype(np.float32), mix(skin, pal.shadow, 0.4), 0.3, "normal")
    # hair cap
    cap_pts = []
    for i in range(21):
        a = np.pi + i * np.pi / 20
        cap_pts.append((x + np.cos(a) * hw * 1.15, cy - hh * 0.02 + np.sin(a) * hh * 0.6))
    cap_pts += [(x + hw * 1.15, cy - hh * 0.05), (x + hw * 0.6, cy - hh * 0.26), (x - hw * 0.6, cy - hh * 0.26), (x - hw * 1.15, cy - hh * 0.05)]
    m = poly_mask(cv, cap_pts, feather=0.8)
    mask_gradient_h(cv, m, hair_hi if from_left else hair, hair if from_left else hair_hi, 0.98)
    if long_hair:
        for side in (-1, 1):
            pts = [(x + side * hw * 1.0, cy - hh * 0.1), (x + side * hw * 1.25, cy + hh * 0.35), (x + side * hw * 1.05, cy + hh * 0.75),
                   (x + side * hw * 0.8, cy + hh * 0.3)]
            cv.polygon(pts, mix(hair, hair_dark, 0.25), 0.95, feather=0.8)
    # eyes (two dark dots/ovals)
    eye_y = cy + hh * 0.03
    er = hh * (0.11 if anime else 0.065)
    for side in (-1, 1):
        ex = x + side * hw * 0.42
        cv.ellipse(ex, eye_y, er * cv.h / cv.w, er * (1.15 if anime else 1.0), (0.12, 0.1, 0.12), 0.95, feather=0.5)
        cv.circle(ex - er * 0.25 * cv.h / cv.w, eye_y - er * 0.3, er * 0.3, (1, 1, 1), 0.9, mode="screen")
    # mouth
    cv.line(x - hw * 0.16, cy + hh * 0.28, x + hw * 0.16, cy + hh * 0.28, mix(skin, (0.6, 0.2, 0.22), 0.6), max(0.002, hh * 0.035), opacity=0.8)
    # hat / crown quick
    attrs = set(obj.attributes) if obj is not None else set()
    if "wearing_crown" in attrs or "crown" in attrs:
        cv.rect(x - hw * 0.8, cy - hh * 0.62, x + hw * 0.8, cy - hh * 0.42, (0.95, 0.78, 0.25), 0.97)
        for k in (-0.5, 0.0, 0.5):
            cv.polygon([(x + k * hw - hw * 0.18, cy - hh * 0.6), (x + k * hw, cy - hh * 0.85), (x + k * hw + hw * 0.18, cy - hh * 0.6)], (0.95, 0.78, 0.25), 0.97)
    if "wearing_hat" in attrs or "hat" in attrs:
        hat_col = mix(hair, (0.2, 0.15, 0.3), 0.5)
        cv.ellipse(x, cy - hh * 0.38, hw * 1.8, hh * 0.1, hat_col, 0.97)
        cv.polygon([(x - hw * 0.9, cy - hh * 0.4), (x + hw * 0.4, cy - hh * 0.95), (x + hw * 0.9, cy - hh * 0.4)], hat_col, 0.97)


# ------------------------------------------------------------------------ robot
def _draw_robot(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator, bust: bool = False) -> None:
    cv = ctx.canvas
    pal = ctx.palette
    metal = (0.66, 0.70, 0.76)
    if obj is not None and obj.color is not None:
        metal = mix(obj.color, (0.66, 0.70, 0.76), 0.55)
    hi, lo = light_gradient(metal, pal, 0.3)
    eye_col = pal.accent2 if rng.random() < 0.5 else (0.35, 0.95, 1.0)
    if bust:
        hw = h * 0.42
        cy = y
        soft_shadow(cv, x, cy + h * 0.9, h * 1.1, h * 0.25, 0.25, pal.shadow)
        # shoulders
        cv.rounded_rect(x - hw * 1.6, cy + h * 0.5, x + hw * 1.6, 1.05, h * 0.12, mix(metal, lo, 0.2), 0.98)
        cv.rounded_rect(x - hw, cy + h * 0.42, x + hw, cy + h * 0.75, h * 0.08, mix(metal, hi, 0.15), 0.98)
        # head box
        cv.rounded_rect(x - hw, cy - h * 0.45, x + hw, cy + h * 0.42, h * 0.16, metal, 0.98)
        cv.rounded_rect(x - hw * 0.78, cy - h * 0.2, x + hw * 0.78, cy + h * 0.22, h * 0.1, (0.06, 0.08, 0.12), 0.98)
        for side in (-1, 1):
            cv.ellipse(x + side * hw * 0.38, cy + h * 0.01, hw * 0.17, h * 0.075, eye_col, 0.98, mode="screen")
            glow(cv, x + side * hw * 0.38, cy + h * 0.01, h * 0.2, eye_col, 0.6, "screen")
        # antenna
        cv.line(x, cy - h * 0.45, x, cy - h * 0.62, mix(metal, lo, 0.3), h * 0.025)
        cv.circle(x, cy - h * 0.64, h * 0.035, pal.accent, 0.98)
        glow(cv, x, cy - h * 0.64, h * 0.14, pal.accent, 0.6, "screen")
        return
    soft_shadow(cv, x, y + h * 0.005, h * 0.26, h * 0.035, 0.42, pal.shadow)
    # legs
    for side in (-1, 1):
        lx0 = x + side * h * 0.085
        cv.rounded_rect(lx0 - h * 0.045, y - h * 0.42, lx0 + h * 0.045, y - h * 0.05, h * 0.02, mix(metal, lo, 0.2), 0.98)
        cv.rounded_rect(lx0 - h * 0.065, y - h * 0.06, lx0 + h * 0.065, y, h * 0.02, mix(metal, hi, 0.1), 0.98)
    # torso
    cv.rounded_rect(x - h * 0.16, y - h * 0.78, x + h * 0.16, y - h * 0.40, h * 0.04, metal, 0.98)
    cv.rounded_rect(x - h * 0.09, y - h * 0.70, x + h * 0.09, y - h * 0.54, h * 0.03, (0.08, 0.1, 0.14), 0.95)
    cv.circle(x, y - h * 0.62, h * 0.028, eye_col, 0.98, mode="screen")
    glow(cv, x, y - h * 0.62, h * 0.12, eye_col, 0.5, "screen")
    # arms
    for side in (-1, 1):
        ax = x + side * h * 0.19
        cv.polyline([(ax, y - h * 0.74), (ax + side * h * 0.05, y - h * 0.58), (ax + side * h * 0.03, y - h * 0.44)], mix(metal, lo, 0.15), h * 0.055)
        cv.circle(ax + side * h * 0.03, y - h * 0.42, h * 0.035, mix(metal, hi, 0.2), 0.98)
    # neck
    cv.rect(x - h * 0.04, y - h * 0.84, x + h * 0.04, y - h * 0.77, mix(metal, lo, 0.3), 0.98)
    # head
    cv.rounded_rect(x - h * 0.115, y - h * 1.0, x + h * 0.115, y - h * 0.84, h * 0.035, metal, 0.98)
    cv.rounded_rect(x - h * 0.085, y - h * 0.955, x + h * 0.085, y - h * 0.885, h * 0.02, (0.05, 0.07, 0.1), 0.98)
    for side in (-1, 1):
        cv.circle(x + side * h * 0.04, y - h * 0.92, h * 0.017, eye_col, 0.98, mode="screen")
        glow(cv, x + side * h * 0.04, y - h * 0.92, h * 0.08, eye_col, 0.55, "screen")
    cv.line(x, y - h * 1.0, x, y - h * 1.08, mix(metal, lo, 0.2), h * 0.015)
    cv.circle(x, y - h * 1.09, h * 0.018, pal.accent, 0.98)
    glow(cv, x, y - h * 1.09, h * 0.08, pal.accent, 0.55, "screen")


def _draw_ghost(ctx: RenderContext, obj, x: float, y: float, h: float, rng: np.random.Generator) -> None:
    cv = ctx.canvas
    col = (0.88, 0.92, 1.0)
    pts = smooth_closed_blob(x, y - h * 0.55, h * 0.28 * cv.h / cv.w, h * 0.42, n=24)
    pts += [(x + h * 0.28 * cv.h / cv.w, y - h * 0.2), (x + h * 0.2, y - h * 0.05), (x + h * 0.1, y - h * 0.12),
            (x, y), (x - h * 0.1, y - h * 0.12), (x - h * 0.2, y - h * 0.05), (x - h * 0.28 * cv.h / cv.w, y - h * 0.2)]
    cv.polygon(pts, col, 0.72, feather=4.0, mode="screen")
    glow(cv, x, y - h * 0.55, h * 0.6, col, 0.35, "screen")
    for side in (-1, 1):
        cv.ellipse(x + side * h * 0.09 * cv.h / cv.w, y - h * 0.62, h * 0.035 * cv.h / cv.w, h * 0.05, (0.08, 0.1, 0.18), 0.9)
    cv.ellipse(x, y - h * 0.44, h * 0.05 * cv.h / cv.w, h * 0.07, (0.08, 0.1, 0.18), 0.85)
