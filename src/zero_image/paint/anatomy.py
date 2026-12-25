"""Procedural human-head construction system (field-2D shapes + materials).

Not an image template: a *parameterised construction system*.  ``head_scene(params)`` builds a
complete field-2D scene (hundreds of shapes) for a human head/bust from anatomical parameters —
head size, yaw/tilt, skin tone, hair colour/style, eye colour, lighting.  Every visible feature
is a separate lit relief (skull, brow ridge, eye socket, eyeball, iris, pupil, catchlight, upper
and lower lids, lash line, a set of eyebrow strands, nose bridge/tip/alae/nostrils, philtrum,
upper lip, lower lip, lip highlight, chin, jaw, cheekbone, nasolabial fold, ears, neck, collar,
shoulders, hair masses and individual hair strands).

The connected LLM calls it from a program (``from`` the sandbox prelude: ``portrait(...)``) or
builds its own shapes with the field-2D API.  Shades are authored in sRGB; the renderer converts
to linear light, shades with GGX + diffuse + AO + cast shadows, and tone-maps.
"""

from __future__ import annotations

import math
from typing import Any


def _mix(a, b, t):
    return [a[i] + (b[i] - a[i]) * t for i in range(3)]


def _shade(c, k):
    if k >= 0:
        return [c[0] + (1 - c[0]) * k, c[1] + (1 - c[1]) * k, c[2] + (1 - c[2]) * k]
    return [max(0.0, c[0] * (1 + k)), max(0.0, c[1] * (1 + k)), max(0.0, c[2] * (1 + k))]


SKIN_TONES = {
    "fair": [0.90, 0.76, 0.66],
    "light": [0.85, 0.68, 0.56],
    "olive": [0.76, 0.60, 0.45],
    "tan": [0.68, 0.50, 0.36],
    "brown": [0.50, 0.34, 0.24],
    "dark": [0.32, 0.21, 0.15],
}
HAIR_COLORS = {
    "black": [0.07, 0.06, 0.06], "brown": [0.24, 0.15, 0.09], "blonde": [0.74, 0.60, 0.34],
    "red": [0.52, 0.22, 0.10], "grey": [0.52, 0.52, 0.54], "white": [0.86, 0.86, 0.88],
    "blue": [0.12, 0.22, 0.55], "pink": [0.85, 0.45, 0.62],
}
EYE_COLORS = {"brown": [0.30, 0.18, 0.08], "blue": [0.22, 0.42, 0.62], "green": [0.20, 0.42, 0.24],
              "hazel": [0.45, 0.32, 0.16], "grey": [0.45, 0.48, 0.52], "amber": [0.62, 0.40, 0.12]}


def _ellipse(cx, cy, rx, ry, mat, z, **kw):
    d = {"type": "ellipse", "cx": cx, "cy": cy, "rx": rx, "ry": ry, "material": mat, "z": z}
    d.update(kw)
    return d


def _capsule(pts, width, mat, z, **kw):
    d = {"type": "capsule", "points": pts, "width": width, "material": mat, "z": z}
    d.update(kw)
    return d


def _box(cx, cy, w, h, mat, z, **kw):
    d = {"type": "box", "cx": cx, "cy": cy, "w": w, "h": h, "material": mat, "z": z}
    d.update(kw)
    return d


def _poly(pts, mat, z, **kw):
    d = {"type": "polygon", "points": pts, "material": mat, "z": z}
    d.update(kw)
    return d


def head_scene(*, cx: float = 0.5, cy: float = 0.47, size: float = 0.20, yaw: float = 0.0, tilt: float = 0.0,
               skin: str | list = "light", hair: str | list = "brown", hairstyle: str = "medium",
               eyes: str | list = "brown", lips: str | list = "natural", eyebrows: str | list | None = None,
               gender: str = "neutral", age: float = 0.0, beard: bool = False, glasses: bool = False,
               lighting: str = "studio", width: int = 576, height: int = 720, seed: int = 0,
               detailed: bool = True, background: str = "studio") -> dict[str, Any]:
    """Build a field-2D scene: a lit human head-and-shoulders portrait.

    cx, cy    — normalised position of the head centre on the canvas
    size      — head half-width (fraction of canvas width); the head spans ~2*size wide
    yaw       — -1..1 head turn (-: looking screen-left, +: looking screen-right)
    tilt      — degrees head tilt
    skin/hair/eyes — names from SKIN_TONES / HAIR_COLORS / EYE_COLORS or explicit [r,g,b] sRGB
    hairstyle — "short" | "medium" | "long" | "bun" | "bald" | "curly"
    gender    — "female" | "male" | "neutral" (jaw width, brow weight, lips)
    age       — 0..1 (adds forehead/eye lines when > 0.35)
    beard     — adds facial hair shapes
    glasses   — adds a pair of glasses
    lighting  — "studio" (key + fill + rim), "sunset", "night", "dramatic"
    background— "studio" (dark gradient) | "sky" (day sky)
    detailed  — if False, skip hair strands/eyelashes/micro shapes (fast preview)
    """
    sk = SKIN_TONES.get(skin, skin) if isinstance(skin, str) else skin
    hr = HAIR_COLORS.get(hair, hair) if isinstance(hair, str) else hair
    ec = EYE_COLORS.get(eyes, eyes) if isinstance(eyes, str) else eyes
    lb = lips if not isinstance(lips, str) else _mix(sk, [0.62, 0.22, 0.22], 0.55 if gender != "male" else 0.35)
    eb = eyebrows if eyebrows is not None else _shade(hr, -0.2)
    if isinstance(eb, str):
        eb = HAIR_COLORS.get(eb, hr)

    W, H = int(width), int(height)
    sx = size
    sy = size * (W / float(H))  # y radii are in canvas-height units: rx uses width, ry uses height
    # head geometry in "head units" (1.0 = half head width)
    def X(u):
        return cx + sx * u

    def Y(v):
        return cy + sy * v

    def rot(p):
        if abs(tilt) < 1e-3:
            return p
        a = math.radians(tilt)
        c, s = math.cos(a), math.sin(a)
        dx, dy = (p[0] - cx) * (W / float(H)) * 0.0 + (p[0] - cx), p[1] - cy
        ux = dx / sx
        uy = dy / sy
        return [cx + sx * (ux * c - uy * s), cy + sy * (ux * s + uy * c)]

    mats: dict[str, Any] = {
        "skin": {"albedo": sk, "roughness": 0.46, "height": 0.035, "bevel": 0.9, "noise": 0.055, "noise_scale": 22.0,
                 "noise_color": _mix(sk, [0.55, 0.35, 0.25], 0.5), "specular": 0.6},
        "skin_shadow": {"albedo": _shade(sk, -0.22), "roughness": 0.5, "height": 0.02, "bevel": 0.9,
                        "noise": 0.05, "noise_scale": 22.0, "specular": 0.35},
        "skin_light": {"albedo": _shade(sk, 0.22), "roughness": 0.42, "height": 0.03, "bevel": 0.9,
                       "noise": 0.04, "noise_scale": 22.0, "specular": 0.8},
        "blush": {"albedo": _mix(sk, [0.80, 0.32, 0.28], 0.42), "roughness": 0.55, "height": 0.015, "bevel": 0.95,
                  "noise": 0.04, "noise_scale": 26.0, "specular": 0.3},
        "lip": {"albedo": lb, "roughness": 0.32, "height": 0.035, "bevel": 0.95, "noise": 0.05, "noise_scale": 40.0,
                "specular": 1.1},
        "lip_dark": {"albedo": _shade(lb, -0.35), "roughness": 0.4, "height": 0.02, "bevel": 0.9},
        "lip_light": {"albedo": _shade(lb, 0.22), "roughness": 0.25, "height": 0.03, "bevel": 0.95, "specular": 1.4},
        "hair": {"albedo": hr, "roughness": 0.34, "height": 0.05, "bevel": 0.9, "noise": 0.30, "noise_scale": 55.0,
                 "noise_color": _shade(hr, 0.35), "specular": 1.6},
        "hair_hi": {"albedo": _shade(hr, 0.30), "roughness": 0.26, "height": 0.04, "bevel": 0.9, "noise": 0.25,
                    "noise_scale": 60.0, "specular": 2.0},
        "hair_dark": {"albedo": _shade(hr, -0.35), "roughness": 0.40, "height": 0.04, "bevel": 0.9, "noise": 0.28,
                      "noise_scale": 50.0, "specular": 1.0},
        "sclera": {"albedo": [0.92, 0.90, 0.88], "roughness": 0.18, "height": 0.012, "bevel": 0.95, "specular": 1.4},
        "iris": {"albedo": ec, "roughness": 0.12, "height": 0.018, "bevel": 0.95, "noise": 0.20, "noise_scale": 90.0,
                 "noise_color": _shade(ec, 0.4), "specular": 2.0},
        "iris_dark": {"albedo": _shade(ec, -0.55), "roughness": 0.1, "height": 0.012, "bevel": 0.95, "specular": 1.0},
        "pupil": {"albedo": [0.015, 0.012, 0.012], "roughness": 0.08, "height": 0.012, "bevel": 0.95, "specular": 2.2},
        "catch": {"albedo": [1.0, 1.0, 1.0], "roughness": 0.05, "height": 0.01, "bevel": 0.95,
                  "emission": [1.0, 0.98, 0.95], "emission_strength": 3.0},
        "lash": {"albedo": _shade(hr, -0.45), "roughness": 0.4, "height": 0.02, "bevel": 0.9},
        "brow": {"albedo": eb, "roughness": 0.4, "height": 0.03, "bevel": 0.9, "noise": 0.25, "noise_scale": 70.0},
        "cloth": {"albedo": [0.16, 0.19, 0.26], "roughness": 0.85, "height": 0.03, "bevel": 0.8, "noise": 0.16,
                  "noise_scale": 30.0},
        "cloth_hi": {"albedo": [0.24, 0.28, 0.38], "roughness": 0.8, "height": 0.03, "bevel": 0.85, "noise": 0.14,
                     "noise_scale": 28.0},
        "frame": {"albedo": [0.06, 0.06, 0.07], "roughness": 0.25, "height": 0.02, "bevel": 0.8, "metallic": 0.4},
        "lens": {"albedo": [0.75, 0.82, 0.90], "roughness": 0.05, "height": 0.004, "bevel": 0.5, "opacity": 0.18,
                 "specular": 2.0},
        "beard": {"albedo": _shade(hr, -0.15), "roughness": 0.45, "height": 0.04, "bevel": 0.9, "noise": 0.35,
                  "noise_scale": 80.0},
    }

    z = [0.0]

    def nz(step: float = 0.01) -> float:
        z[0] += step
        return z[0]

    shapes: list[dict[str, Any]] = []

    def add(shape: dict[str, Any]) -> None:
        shape["z"] = nz()
        if abs(tilt) > 1e-3 and shape["type"] in ("ellipse", "box", "capsule", "polygon"):
            if shape["type"] == "ellipse" or shape["type"] == "box":
                shape["angle"] = float(shape.get("angle", 0.0)) + tilt
            elif shape["type"] == "capsule":
                shape["points"] = [rot(p) for p in shape["points"]]
            else:
                shape["points"] = [rot(p) for p in shape["points"]]
        if shape["type"] in ("ellipse", "box") and abs(tilt) > 1e-3:
            p = rot([shape["cx"], shape["cy"]])
            shape["cx"], shape["cy"] = p
        shapes.append(shape)

    jaw_w = 0.86 if gender == "female" else 0.96 if gender == "male" else 0.90
    brow_lift = -0.02 if gender == "female" else 0.0
    lip_scale = 1.15 if gender == "female" else 1.0
    eye_y = -0.03
    eye_dx = 0.42
    eye_rx, eye_ry = 0.135, 0.062

    # ------------------------------------------------------------------ shoulders / collar / neck
    add(_poly([rot([X(-1.85), Y(2.9)]), rot([X(-1.62), Y(1.42)]), rot([X(-0.78), Y(1.0)]), rot([X(0.0), Y(0.86)]),
               rot([X(0.78), Y(1.0)]), rot([X(1.62), Y(1.42)]), rot([X(1.85), Y(2.9)])], "cloth", 0, soft=0.006))
    add(_poly([rot([X(-0.72), Y(1.02)]), rot([X(0.0), Y(0.88)]), rot([X(0.72), Y(1.02)]), rot([X(0.55), Y(1.30)]),
               rot([X(0.0), Y(1.18)]), rot([X(-0.55), Y(1.30)])], "cloth_hi", 0, soft=0.004))
    # neck column + shadows
    add(_box(X(0.0), Y(0.95), sx * 0.78, sy * 0.72, "skin", 0, round=0.55, soft=0.004))
    add(_ellipse(X(0.0), Y(0.82), sx * 0.46, sy * 0.24, "skin_shadow", 0, soft=0.008, opacity=0.85))
    add(_ellipse(X(-0.20), Y(1.02), sx * 0.16, sy * 0.30, "skin_shadow", 0, soft=0.012, opacity=0.5))
    add(_ellipse(X(0.22), Y(1.02), sx * 0.16, sy * 0.30, "skin_shadow", 0, soft=0.012, opacity=0.5))
    add(_ellipse(X(0.0), Y(1.28), sx * 0.52, sy * 0.10, "skin_light", 0, soft=0.014, opacity=0.35))  # collar bone light

    # ------------------------------------------------------------------ hair back mass
    if hairstyle != "bald":
        back_h = {"short": 1.30, "medium": 1.45, "long": 1.95, "bun": 1.28, "curly": 1.50}.get(hairstyle, 1.4)
        add(_ellipse(X(0.0), Y(-0.10), sx * 1.20, sy * (1.05 + 0.25 * (back_h - 1.3)), "hair_dark", 0, soft=0.008))
        if hairstyle == "long":
            add(_poly([rot([X(-1.14), Y(-0.2)]), rot([X(-1.05), Y(0.9)]), rot([X(-0.95), Y(1.55)]), rot([X(-0.55), Y(1.62)]),
                       rot([X(-0.62), Y(0.75)]), rot([X(-0.55), Y(-0.1)])], "hair_dark", 0, soft=0.006))
            add(_poly([rot([X(1.14), Y(-0.2)]), rot([X(1.05), Y(0.9)]), rot([X(0.95), Y(1.55)]), rot([X(0.55), Y(1.62)]),
                       rot([X(0.62), Y(0.75)]), rot([X(0.55), Y(-0.1)])], "hair_dark", 0, soft=0.006))
        if hairstyle == "bun":
            add(_ellipse(X(0.0), Y(-1.26), sx * 0.42, sy * 0.38, "hair", 0, soft=0.006))

    # ------------------------------------------------------------------ ears
    for sgn in (-1.0, 1.0):
        ex = X(sgn * 0.98)
        ey = Y(0.04)
        add(_ellipse(ex, ey, sx * 0.13, sy * 0.26, "skin_shadow", 0, angle=sgn * 8.0, soft=0.004))
        add(_ellipse(ex + sgn * sx * 0.02, ey, sx * 0.085, sy * 0.20, "skin", 0, angle=sgn * 8.0, soft=0.005))
        add(_ellipse(ex + sgn * sx * 0.005, ey + sy * 0.02, sx * 0.045, sy * 0.12, "skin_shadow", 0, soft=0.006, opacity=0.8))

    # ------------------------------------------------------------------ cranium / face mass
    add(_ellipse(X(0.0), Y(-0.18), sx * 0.95, sy * 1.05, "skin", 0, soft=0.004))          # skull + forehead
    add(_ellipse(X(0.0), Y(0.30), sx * jaw_w * 0.80, sy * 0.62, "skin", 0, soft=0.006))   # lower face / jaw mass
    add(_ellipse(X(0.0), Y(0.72), sx * 0.44, sy * 0.26, "skin", 0, soft=0.008))            # chin
    # jaw shading (under the jaw line) and temple shadows
    for sgn in (-1.0, 1.0):
        add(_ellipse(X(sgn * jaw_w * 0.66), Y(0.52), sx * 0.20, sy * 0.30, "skin_shadow", 0, angle=sgn * 22.0,
                     soft=0.016, opacity=0.35))
        add(_ellipse(X(sgn * 0.80), Y(-0.35), sx * 0.16, sy * 0.34, "skin_shadow", 0, soft=0.02, opacity=0.30))
    # cheekbones / blush
    for sgn in (-1.0, 1.0):
        add(_ellipse(X(sgn * 0.52), Y(0.26), sx * 0.26, sy * 0.13, "skin_light", 0, soft=0.02, opacity=0.35))
        add(_ellipse(X(sgn * 0.55), Y(0.36), sx * 0.20, sy * 0.11, "blush", 0, soft=0.022, opacity=0.55))
    # forehead highlight
    add(_ellipse(X(-0.12), Y(-0.55), sx * 0.36, sy * 0.17, "skin_light", 0, soft=0.03, opacity=0.42))
    # nasolabial folds
    for sgn in (-1.0, 1.0):
        add(_capsule([rot([X(sgn * 0.24), Y(0.30)]), rot([X(sgn * 0.40), Y(0.50)])], sx * 0.035, "skin_shadow", 0, soft=0.008,
                     opacity=0.45))

    # ------------------------------------------------------------------ brow ridge and eye sockets
    for sgn in (-1.0, 1.0):
        ex = sgn * eye_dx
        add(_ellipse(X(ex), Y(eye_y - 0.10), sx * 0.30, sy * 0.11, "skin_shadow", 0, angle=sgn * -8.0, soft=0.016,
                     opacity=0.45))
        add(_ellipse(X(ex), Y(eye_y - 0.20), sx * 0.30, sy * 0.055, "skin_light", 0, soft=0.01, opacity=0.5))
        # eyeball (sclera) clipped to a slight egg shape
        add(_ellipse(X(ex), Y(eye_y), sx * eye_rx, sy * eye_ry, "sclera", 0, soft=0.002))
        # iris / pupil / catchlight (gaze shifted by yaw)
        gx = ex + yaw * 0.055
        add(_ellipse(X(gx), Y(eye_y + 0.004), sx * 0.070, sy * 0.052, "iris", 0, soft=0.002))
        add(_ellipse(X(gx), Y(eye_y + 0.004), sx * 0.060, sy * 0.045, "iris_dark", 0, soft=0.004, opacity=0.35))
        add(_ellipse(X(gx), Y(eye_y + 0.004), sx * 0.032, sy * 0.032, "pupil", 0, soft=0.002))
        add(_ellipse(X(gx - 0.022), Y(eye_y - 0.012), sx * 0.014, sy * 0.012, "catch", 0, soft=0.003))
        add(_ellipse(X(gx + 0.020), Y(eye_y + 0.016), sx * 0.007, sy * 0.006, "catch", 0, soft=0.002, opacity=0.6))
        # upper lid shadow + lash line + crease
        add(_capsule([rot([X(ex - eye_rx * 0.95), Y(eye_y - 0.012)]), rot([X(ex), Y(eye_y - 0.052)]),
                      rot([X(ex + eye_rx * 0.95), Y(eye_y - 0.012)])], sx * 0.030, "skin_shadow", 0, soft=0.004))
        add(_capsule([rot([X(ex - eye_rx * 0.98), Y(eye_y - 0.018)]), rot([X(ex), Y(eye_y - 0.060)]),
                      rot([X(ex + eye_rx * 0.98), Y(eye_y - 0.018)])], sx * 0.022, "lash", 0, soft=0.003))
        if detailed:
            for k in range(5):  # eyelashes
                t = -0.8 + 0.4 * k
                bx = ex + t * eye_rx
                add(_capsule([rot([X(bx), Y(eye_y - 0.055)]), rot([X(bx + 0.02), Y(eye_y - 0.085)])], sx * 0.010,
                             "lash", 0, soft=0.002))
        # lower lid line
        add(_capsule([rot([X(ex - eye_rx * 0.85), Y(eye_y + 0.030)]), rot([X(ex), Y(eye_y + 0.050)]),
                      rot([X(ex + eye_rx * 0.85), Y(eye_y + 0.030)])], sx * 0.014, "skin_shadow", 0, soft=0.003, opacity=0.7))
        # lid crease
        add(_capsule([rot([X(ex - eye_rx * 1.10), Y(eye_y - 0.105)]), rot([X(ex), Y(eye_y - 0.125)]),
                      rot([X(ex + eye_rx * 1.10), Y(eye_y - 0.105)])], sx * 0.016, "skin_shadow", 0, soft=0.006, opacity=0.55))
        # eyebrow: an arc of strands
        n_brow = 16 if detailed else 6
        for k in range(n_brow):
            t = k / (n_brow - 1.0)
            bx = ex + (-eye_rx * 1.15 + t * eye_rx * 2.35)
            by = eye_y - 0.138 - 0.030 * math.sin(t * math.pi) + brow_lift
            add(_capsule([rot([X(bx), Y(by)]), rot([X(bx + 0.045), Y(by - 0.022)])], sx * 0.020, "brow", 0, soft=0.003))

    # ------------------------------------------------------------------ nose
    add(_capsule([rot([X(0.0), Y(-0.06)]), rot([X(0.0), Y(0.16)])], sx * 0.075, "skin", 0, soft=0.006))       # bridge
    add(_ellipse(X(-0.03), Y(-0.03), sx * 0.05, sy * 0.14, "skin_light", 0, soft=0.012, opacity=0.55))         # bridge light
    for sgn in (-1.0, 1.0):
        add(_ellipse(X(sgn * 0.085), Y(0.08), sx * 0.055, sy * 0.16, "skin_shadow", 0, soft=0.012, opacity=0.45))  # sides
    add(_ellipse(X(0.0), Y(0.24), sx * 0.105, sy * 0.085, "skin", 0, soft=0.005))                                # tip
    add(_ellipse(X(-0.025), Y(0.215), sx * 0.035, sy * 0.030, "skin_light", 0, soft=0.006, opacity=0.8))        # tip light
    for sgn in (-1.0, 1.0):
        add(_ellipse(X(sgn * 0.105), Y(0.255), sx * 0.052, sy * 0.050, "skin", 0, soft=0.005))                    # alae
        add(_ellipse(X(sgn * 0.075), Y(0.285), sx * 0.030, sy * 0.020, "skin_shadow", 0, soft=0.004))             # nostril
    add(_ellipse(X(0.0), Y(0.32), sx * 0.16, sy * 0.045, "skin_shadow", 0, soft=0.012, opacity=0.55))            # under nose
    # philtrum
    add(_capsule([rot([X(0.0), Y(0.345)]), rot([X(0.0), Y(0.42)])], sx * 0.030, "skin_shadow", 0, soft=0.006, opacity=0.5))

    # ------------------------------------------------------------------ mouth
    my = 0.50
    lw = 0.29 * lip_scale
    # upper lip (cupid's bow) and lower lip
    add(_ellipse(X(0.0), Y(my - 0.028), sx * lw * 0.95, sy * 0.055, "lip", 0, soft=0.004))
    add(_ellipse(X(-0.09), Y(my - 0.048), sx * lw * 0.45, sy * 0.045, "lip", 0, soft=0.005, angle=-8.0))
    add(_ellipse(X(0.09), Y(my - 0.048), sx * lw * 0.45, sy * 0.045, "lip", 0, soft=0.005, angle=8.0))
    add(_ellipse(X(0.0), Y(my + 0.038), sx * lw * 0.82, sy * 0.068, "lip", 0, soft=0.004))
    add(_ellipse(X(0.0), Y(my + 0.045), sx * lw * 0.45, sy * 0.030, "lip_light", 0, soft=0.008, opacity=0.75))
    # mouth line, corners, under-lip shadow
    add(_capsule([rot([X(-lw), Y(my + 0.005)]), rot([X(0.0), Y(my + 0.012)]), rot([X(lw), Y(my + 0.005)])],
                 sx * 0.020, "lip_dark", 0, soft=0.003))
    for sgn in (-1.0, 1.0):
        add(_ellipse(X(sgn * lw), Y(my + 0.012), sx * 0.030, sy * 0.022, "lip_dark", 0, soft=0.006, opacity=0.8))
    add(_ellipse(X(0.0), Y(my + 0.125), sx * lw * 0.55, sy * 0.035, "skin_shadow", 0, soft=0.012, opacity=0.6))
    # chin light and shadow under lower lip
    add(_ellipse(X(0.0), Y(0.70), sx * 0.20, sy * 0.10, "skin_light", 0, soft=0.02, opacity=0.40))

    # ------------------------------------------------------------------ beard
    if beard:
        add(_ellipse(X(0.0), Y(0.56), sx * jaw_w * 0.78, sy * 0.55, "beard", 0, soft=0.02, opacity=0.85))
        add(_ellipse(X(0.0), Y(0.45), sx * lw * 1.05, sy * 0.10, "beard", 0, soft=0.006))
        for sgn in (-1.0, 1.0):
            add(_ellipse(X(sgn * 0.36), Y(0.60), sx * 0.16, sy * 0.26, "beard", 0, soft=0.014, opacity=0.8))

    # ------------------------------------------------------------------ hair front: fringe, side masses, strands
    if hairstyle != "bald":
        add(_ellipse(X(0.0), Y(-0.78), sx * 1.02, sy * 0.52, "hair", 0, soft=0.006))       # top mass
        add(_ellipse(X(0.0), Y(-0.92), sx * 0.92, sy * 0.22, "hair_hi", 0, soft=0.02, opacity=0.45))  # sheen
        # side locks framing the face
        for sgn in (-1.0, 1.0):
            add(_ellipse(X(sgn * 0.98), Y(-0.32), sx * 0.22, sy * 0.60, "hair", 0, soft=0.008, angle=sgn * 6.0))
            add(_ellipse(X(sgn * 1.06), Y(0.18), sx * 0.14, sy * 0.42, "hair_dark", 0, soft=0.008, angle=sgn * 4.0))
        # fringe (hairline): a soft arc over the forehead
        add(_poly([rot([X(-0.92), Y(-0.52)]), rot([X(-0.55), Y(-0.78)]), rot([X(0.0), Y(-0.88)]),
                    rot([X(0.55), Y(-0.78)]), rot([X(0.92), Y(-0.52)]), rot([X(0.80), Y(-0.66)]),
                    rot([X(0.45), Y(-0.96)]), rot([X(0.0), Y(-1.02)]), rot([X(-0.45), Y(-0.96)]),
                    rot([X(-0.80), Y(-0.66)])], "hair", 0, soft=0.006))
        if hairstyle == "curly":
            g = _rand(seed + 5)
            for k in range(30 if detailed else 10):
                a = g() * 6.28
                rr = 0.75 + 0.45 * g()
                add(_ellipse(X(math.cos(a) * rr), Y(-0.35 + math.sin(a) * rr * 0.9), sx * (0.16 + 0.10 * g()),
                             sy * (0.14 + 0.08 * g()), "hair" if g() > 0.4 else "hair_hi", 0, soft=0.007))
        if detailed:
            # individual hair strands: thin capsules following the flow from the crown
            g = _rand(seed + 11)
            n = 46 if hairstyle in ("medium", "long") else 30
            for k in range(n):
                side = -1.0 if k % 2 == 0 else 1.0
                t = g()
                x0 = side * (0.10 + 0.95 * t)
                y0 = -1.05 + 0.30 * g()
                x1 = x0 * (1.10 + 0.15 * g()) + side * 0.12 * g()
                y1 = y0 + (0.55 + 0.55 * g()) * (1.4 if hairstyle == "long" else 1.0)
                add(_capsule([rot([X(x0), Y(y0)]), rot([X((x0 + x1) * 0.5 + side * 0.06), Y((y0 + y1) * 0.5)]),
                              rot([X(x1), Y(y1)])], sx * (0.022 + 0.018 * g()),
                             "hair_hi" if g() > 0.62 else ("hair_dark" if g() > 0.3 else "hair"), 0, soft=0.004))
            # fringe strands over the forehead
            for k in range(16):
                t = g()
                x0 = -0.72 + 1.44 * t
                add(_capsule([rot([X(x0), Y(-0.80)]), rot([X(x0 + (g() - 0.5) * 0.25), Y(-0.42 + 0.18 * g())])],
                             sx * (0.016 + 0.012 * g()), "hair" if g() > 0.45 else "hair_hi", 0, soft=0.004))

    # ------------------------------------------------------------------ age lines
    if age > 0.35:
        a = min(1.0, (age - 0.35) / 0.5)
        for k in range(3):
            yy = -0.42 - 0.075 * k
            add(_capsule([rot([X(-0.34 + 0.05 * k), Y(yy)]), rot([X(0.0), Y(yy - 0.012)]),
                          rot([X(0.34 - 0.05 * k), Y(yy)])], sx * 0.014, "skin_shadow", 0, soft=0.006, opacity=0.5 * a))
        for sgn in (-1.0, 1.0):
            add(_capsule([rot([X(sgn * 0.62), Y(eye_y - 0.04)]), rot([X(sgn * 0.86), Y(eye_y - 0.10)])], sx * 0.014,
                         "skin_shadow", 0, soft=0.005, opacity=0.5 * a))
            add(_capsule([rot([X(sgn * 0.24), Y(0.34)]), rot([X(sgn * 0.44), Y(0.56)])], sx * 0.018, "skin_shadow", 0,
                         soft=0.008, opacity=0.55 * a))

    # ------------------------------------------------------------------ glasses
    if glasses:
        for sgn in (-1.0, 1.0):
            ex = sgn * eye_dx
            add(_ellipse(X(ex), Y(eye_y), sx * 0.26, sy * 0.19, "lens", 0, soft=0.003))
            add(_capsule([rot([X(ex - 0.25), Y(eye_y - 0.02)]), rot([X(ex - 0.20), Y(eye_y - 0.17)]),
                          rot([X(ex + 0.20), Y(eye_y - 0.17)]), rot([X(ex + 0.25), Y(eye_y - 0.02)]),
                          rot([X(ex + 0.20), Y(eye_y + 0.15)]), rot([X(ex - 0.20), Y(eye_y + 0.15)])],
                         sx * 0.028, "frame", 0, soft=0.003, closed=True))
        add(_capsule([rot([X(-0.17), Y(eye_y - 0.08)]), rot([X(0.17), Y(eye_y - 0.08)])], sx * 0.024, "frame", 0, soft=0.003))
        for sgn in (-1.0, 1.0):
            add(_capsule([rot([X(sgn * 0.62), Y(eye_y - 0.10)]), rot([X(sgn * 0.96), Y(eye_y - 0.02)])], sx * 0.024,
                         "frame", 0, soft=0.003))

    # ------------------------------------------------------------------ background, lights, post
    if background == "sky":
        bg = {"type": "asset_sky", "horizon": 0.70, "top": [0.20, 0.42, 0.78], "mid": [0.55, 0.72, 0.90],
              "low": [0.86, 0.88, 0.90], "clouds": 0.45}
    else:
        bg = {"type": "radial", "center": [0.5, 0.40], "radii": [0.95, 0.95],
              "colors": [[0.26, 0.25, 0.28], [0.12, 0.12, 0.15], [0.05, 0.05, 0.065]]}

    lights: list[dict[str, Any]] = []
    if lighting == "sunset":
        lights = [{"type": "directional", "direction": [0.58, -0.30, -0.76], "color": [1.0, 0.68, 0.42], "intensity": 2.8},
                  {"type": "ambient", "color": [0.60, 0.50, 0.60], "intensity": 0.70},
                  {"type": "point", "position": [0.20, 0.32], "height": 0.14, "radius": 0.20,
                   "color": [1.0, 0.74, 0.48], "intensity": 0.9}]
    elif lighting == "night":
        lights = [{"type": "directional", "direction": [0.40, -0.42, -0.82], "color": [0.62, 0.74, 1.0], "intensity": 1.8},
                  {"type": "ambient", "color": [0.34, 0.40, 0.62], "intensity": 0.75},
                  {"type": "point", "position": [0.24, 0.30], "height": 0.08, "radius": 0.16,
                   "color": [1.0, 0.72, 0.36], "intensity": 1.0}]
    elif lighting == "dramatic":
        lights = [{"type": "directional", "direction": [-0.80, -0.22, -0.56], "color": [1.0, 0.93, 0.82], "intensity": 3.0},
                  {"type": "point", "position": [0.30, 0.35], "height": 0.12, "radius": 0.22,
                   "color": [0.55, 0.68, 1.0], "intensity": 0.8},
                  {"type": "ambient", "color": [0.42, 0.45, 0.58], "intensity": 0.65}]
    else:  # studio three-point (soft key + fill + rim + ambient)
        lights = [{"type": "directional", "direction": [-0.50, -0.38, -0.80], "color": [1.0, 0.94, 0.86], "intensity": 2.4},
                  {"type": "point", "position": [0.22, 0.34], "height": 0.16, "radius": 0.26,
                   "color": [0.62, 0.72, 0.98], "intensity": 1.0},
                  {"type": "directional", "direction": [0.80, 0.10, -0.60], "color": [0.90, 0.93, 1.0], "intensity": 0.9},
                  {"type": "ambient", "color": [0.62, 0.64, 0.74], "intensity": 0.75}]

    post = {"exposure": 1.22, "contrast": 1.05, "saturation": 1.05, "temperature": 0.05, "bloom": 0.16,
            "bloom_threshold": 0.80, "vignette": 0.0, "grain": 0.0, "dof": 0.12, "fog": 0.0,
            "camera": {"fill": 0.14, "micro_contrast": 0.45, "chromatic_aberration": 0.0012, "flare": 0.08,
                       "vignette": 0.30, "grain": 0.016}}
    return {"name": f"portrait ({hairstyle}, {lighting})", "width": W, "height": H, "background": bg,
            "materials": mats, "shapes": shapes, "lights": lights, "post": post,
            "render": {"aa": 1, "soft_shadows": True, "shadow_steps": 20}}


def _rand(seed: int):
    st = [float(seed) * 0.731 + 0.12345]

    def nxt():
        st[0] = (st[0] * 1664525.0 + 1013904223.0) % 4294967296.0
        return st[0] / 4294967296.0
    return nxt
