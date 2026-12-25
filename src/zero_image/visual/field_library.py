"""Field-scene building blocks for LLM-authored scene programs.

Pure functions returning plain dicts (materials, shapes, lights, post).  They are
exposed to sandboxed scene programs as ``fl`` so an LLM can compose a rich
continuous-field scene in a few lines:

    scene = fl.compose("sunset sea", 384, 384,
                       bg=fl.sky_sunset(), parts=[fl.mountains(), fl.sea(), fl.boat()],
                       lights=fl.light_sunset())
"""
from __future__ import annotations

import math

__all__ = ["compose", "sky_sunset", "sky_night", "sky_storm", "sky_day", "sky_underwater",
           "light_sunset", "light_night", "light_day", "light_storm", "camera_post",
           "mountains", "sea", "boat", "forest", "city_night", "castle", "sports_car",
           "spaceship", "library_interior", "underwater_reef", "anime_bust", "dog_bust"]


def compose(name: str, width: int, height: int, bg: dict, parts: list, lights: list,
            post: dict | None = None, render: dict | None = None, extra_materials: dict | None = None) -> dict:
    """Assemble a field scene from parts = [{"materials":{}, "shapes":[], "z":0}, ...]."""
    materials: dict = {}
    shapes: list = []
    z0 = 0.0
    for part in parts:
        for k, v in (part.get("materials") or {}).items():
            materials[k] = v
        for s in part.get("shapes") or []:
            s = dict(s)
            s["z"] = float(s.get("z", 0.0)) + z0
            shapes.append(s)
        z0 += float(part.get("z", 10.0))
    for k, v in (extra_materials or {}).items():
        materials[k] = v
    p = {"exposure": 1.0, "contrast": 1.03, "saturation": 1.05, "bloom": 0.12, "vignette": 0.0,
         "grain": 0.0, "dof": 0.0, "fog": 0.0, "camera": True}
    if post:
        p.update(post)
    r = {"aa": 1, "soft_shadows": True, "shadow_steps": 16}
    if render:
        r.update(render)
    return {"name": name, "width": int(width), "height": int(height), "background": bg,
            "materials": materials, "shapes": shapes, "lights": lights, "post": p, "render": r}


# ----------------------------------------------------------------------------- skies / lights / post
def sky_day() -> dict:
    return {"type": "asset_sky", "horizon": 0.60, "top": [0.30, 0.48, 0.78], "mid": [0.55, 0.70, 0.90],
            "low": [0.86, 0.88, 0.86], "sun": [0.74, 0.16], "sun_radius": 0.03, "sun_color": [1.0, 0.96, 0.86],
            "clouds": 0.45, "cloud_color": [0.98, 0.98, 0.99]}


def sky_sunset() -> dict:
    return {"type": "asset_sky", "horizon": 0.58, "top": [0.16, 0.18, 0.42], "mid": [0.72, 0.34, 0.26],
            "low": [0.99, 0.62, 0.28], "sun": [0.52, 0.55], "sun_radius": 0.06, "sun_color": [1.0, 0.72, 0.38],
            "clouds": 0.55, "cloud_color": [1.0, 0.62, 0.42]}


def sky_night() -> dict:
    return {"type": "asset_sky", "horizon": 0.60, "top": [0.02, 0.03, 0.09], "mid": [0.06, 0.08, 0.20],
            "low": [0.16, 0.14, 0.28], "sun": [0.76, 0.16], "sun_radius": 0.022, "sun_color": [0.78, 0.84, 1.0],
            "clouds": 0.25, "cloud_color": [0.22, 0.24, 0.36]}


def sky_storm() -> dict:
    return {"type": "asset_sky", "horizon": 0.62, "top": [0.10, 0.11, 0.14], "mid": [0.22, 0.23, 0.27],
            "low": [0.38, 0.38, 0.40], "clouds": 0.85, "cloud_color": [0.30, 0.31, 0.36]}


def sky_underwater() -> dict:
    return {"type": "linear", "colors": [[0.02, 0.20, 0.34], [0.05, 0.42, 0.56], [0.20, 0.62, 0.70]],
            "p0": [0.5, 0.0], "p1": [0.5, 1.0]}


def light_day() -> list:
    return [{"type": "directional", "direction": [-0.45, -0.55, -0.70], "color": [1.0, 0.96, 0.90], "intensity": 2.4},
            {"type": "ambient", "color": [0.62, 0.68, 0.82], "intensity": 0.75}]


def light_sunset() -> list:
    return [{"type": "directional", "direction": [0.55, -0.25, -0.80], "color": [1.0, 0.66, 0.38], "intensity": 2.6},
            {"type": "ambient", "color": [0.52, 0.42, 0.55], "intensity": 0.70}]


def light_night() -> list:
    return [{"type": "directional", "direction": [0.35, -0.55, -0.75], "color": [0.55, 0.68, 1.0], "intensity": 1.5},
            {"type": "ambient", "color": [0.22, 0.26, 0.42], "intensity": 0.70}]


def light_storm() -> list:
    return [{"type": "directional", "direction": [-0.30, -0.60, -0.74], "color": [0.80, 0.86, 1.0], "intensity": 1.9},
            {"type": "ambient", "color": [0.40, 0.42, 0.50], "intensity": 0.70}]


def camera_post(**kw) -> dict:
    p = {"exposure": 1.0, "contrast": 1.04, "saturation": 1.06, "bloom": 0.14, "vignette": 0.0, "grain": 0.0,
         "camera": {"fill": 0.10, "micro_contrast": 0.5, "chromatic_aberration": 0.0015, "flare": 0.10,
                    "vignette": 0.26, "grain": 0.018}}
    p.update(kw)
    return p


# ----------------------------------------------------------------------------- landscape parts
def _ridge_poly(x0: float, x1: float, base: float, amp: float, n: int, seed: int, flip: bool = False) -> list:
    pts = [[x0, 1.0]]
    for i in range(n + 1):
        t = i / n
        x = x0 + (x1 - x0) * t
        h = (math.sin(t * 3.1 + seed * 1.7) * 0.5 + math.sin(t * 7.3 + seed * 2.9) * 0.28
             + math.sin(t * 13.1 + seed) * 0.14 + math.sin(t * 23.7 + seed * 3.3) * 0.08)
        pts.append([x, base - amp * (0.5 + 0.5 * h)])
    pts.append([x1, 1.0])
    return pts


def mountains(base: float = 0.58, amp: float = 0.26, layers: int = 3) -> dict:
    mats, shapes = {}, []
    for i in range(layers):
        name = f"ridge{i}"
        shade = 0.16 + 0.12 * i
        mats[name] = {"albedo": [shade * 0.9, shade * 0.95, shade * 1.25], "roughness": 0.95, "height": 0.04,
                      "bevel": 0.85, "noise": 0.35, "noise_scale": 7.0, "noise_color": [0.5, 0.52, 0.6]}
        b = base - 0.06 * (layers - 1 - i)
        shapes.append({"type": "polygon", "points": _ridge_poly(-0.02, 1.02, b, amp * (0.65 + 0.2 * i), 22, i + 1),
                       "material": name, "z": i})
    return {"materials": mats, "shapes": shapes, "z": 1.0}


def sea(horizon: float = 0.62, material: str = "sea", sunset: bool = False) -> dict:
    alb = [0.20, 0.12, 0.12] if sunset else [0.04, 0.10, 0.16]
    mats = {material: {"albedo": alb, "roughness": 0.10, "metallic": 0.35, "height": 0.012, "bevel": 0.25,
                       "noise": 0.16, "noise_scale": 40.0, "noise_color": [0.5, 0.5, 0.55],
                       "tex": "water", "tex_scale": 3.0, "tex_strength": 0.7}}
    shapes = [{"type": "plane", "cx": 0.5, "cy": 0.5 * (horizon + 1.0), "w": 1.02, "h": 1.02 - horizon + 0.02,
               "material": material, "z": 0}]
    # wave strokes
    mats["wave"] = {"albedo": [0.72, 0.70, 0.70] if sunset else [0.62, 0.72, 0.80], "roughness": 0.15,
                    "height": 0.02, "bevel": 0.5, "opacity": 0.55, "soft": 0.004}
    for i in range(14):
        y = horizon + 0.02 + 0.028 * i
        x = 0.08 + 0.06 * ((i * 37) % 13)
        w = 0.05 + 0.02 * (i % 4)
        shapes.append({"type": "capsule", "points": [[x, y], [x + w, y + 0.006]], "width": 0.006 + 0.002 * (i % 3),
                       "material": "wave", "z": 1 + i * 0.01})
    return {"materials": mats, "shapes": shapes, "z": 1.0}


def boat(cx: float = 0.5, cy: float = 0.66, scale: float = 1.0) -> dict:
    s = scale
    mats = {"hull": {"albedo": [0.34, 0.10, 0.09], "roughness": 0.55, "height": 0.05, "bevel": 0.8,
                     "tex": "wood", "tex_scale": 2.0, "tex_strength": 0.6},
            "deck": {"albedo": [0.62, 0.52, 0.40], "roughness": 0.7, "height": 0.03, "bevel": 0.7},
            "cabin": {"albedo": [0.86, 0.84, 0.78], "roughness": 0.5, "height": 0.05, "bevel": 0.7},
            "glass": {"albedo": [0.12, 0.18, 0.24], "roughness": 0.08, "metallic": 0.4, "height": 0.01, "bevel": 0.5},
            "mast": {"albedo": [0.30, 0.24, 0.18], "roughness": 0.6, "height": 0.03, "bevel": 0.8}}
    shapes = [
        {"type": "polygon", "points": [[cx - 0.14 * s, cy], [cx + 0.14 * s, cy], [cx + 0.09 * s, cy + 0.055 * s],
                                       [cx - 0.10 * s, cy + 0.055 * s]], "material": "hull", "z": 1},
        {"type": "box", "cx": cx + 0.005 * s, "cy": cy - 0.012 * s, "w": 0.11 * s, "h": 0.030 * s, "round": 0.3,
         "material": "deck", "z": 2},
        {"type": "box", "cx": cx - 0.012 * s, "cy": cy - 0.052 * s, "w": 0.075 * s, "h": 0.055 * s, "round": 0.2,
         "material": "cabin", "z": 3},
        {"type": "box", "cx": cx - 0.012 * s, "cy": cy - 0.062 * s, "w": 0.055 * s, "h": 0.020 * s, "round": 0.2,
         "material": "glass", "z": 4},
        {"type": "capsule", "points": [[cx + 0.03 * s, cy - 0.02 * s], [cx + 0.04 * s, cy - 0.16 * s]],
         "width": 0.008 * s, "material": "mast", "z": 3},
        {"type": "capsule", "points": [[cx + 0.04 * s, cy - 0.15 * s], [cx + 0.11 * s, cy - 0.06 * s]],
         "width": 0.005 * s, "material": "mast", "z": 3},
    ]
    # portholes, hull stripe, fishing rods, net floats, flag, wake
    mats["stripe"] = {"albedo": [0.86, 0.84, 0.78], "roughness": 0.5, "height": 0.03, "bevel": 0.7}
    mats["flag"] = {"albedo": [0.90, 0.24, 0.18], "roughness": 0.7, "height": 0.02, "bevel": 0.6}
    mats["wake"] = {"albedo": [0.92, 0.90, 0.88], "roughness": 0.3, "height": 0.01, "bevel": 0.4, "opacity": 0.45,
                    "soft": 0.006}
    mats["rod"] = {"albedo": [0.28, 0.22, 0.16], "roughness": 0.5, "height": 0.02, "bevel": 0.8}
    shapes.append({"type": "capsule", "points": [[cx - 0.135 * s, cy + 0.018 * s], [cx + 0.13 * s, cy + 0.016 * s]],
                   "width": 0.010 * s, "material": "stripe", "z": 1.5})
    for k in range(3):
        shapes.append({"type": "ellipse", "cx": cx + (-0.07 + 0.05 * k) * s, "cy": cy - 0.035 * s, "rx": 0.011 * s,
                       "ry": 0.011 * s, "material": "glass", "z": 3.5})
    for k in range(2):
        shapes.append({"type": "capsule", "points": [[cx - (0.02 + 0.05 * k) * s, cy - 0.02 * s],
                                                     [cx - (0.12 + 0.04 * k) * s, cy - (0.13 + 0.03 * k) * s]],
                       "width": 0.004 * s, "material": "rod", "z": 3.4})
    shapes.append({"type": "polygon", "points": [[cx + 0.04 * s, cy - 0.155 * s], [cx + 0.085 * s, cy - 0.145 * s],
                                                 [cx + 0.04 * s, cy - 0.132 * s]], "material": "flag", "z": 3.3})
    for k in range(3):
        shapes.append({"type": "ellipse", "cx": cx + (0.09 + 0.05 * k) * s, "cy": cy + 0.045 + 0.012 * k,
                       "rx": (0.07 - 0.015 * k) * s, "ry": 0.010 * s, "material": "wake", "z": 1.4})
    return {"materials": mats, "shapes": shapes, "z": 2.0}


def forest(base: float = 0.60, count: int = 16, seed: int = 3) -> dict:
    mats = {"trunk": {"albedo": [0.22, 0.15, 0.10], "roughness": 0.85, "height": 0.05, "bevel": 0.7,
                      "tex": "bark", "tex_scale": 4.0, "tex_strength": 0.6},
            "canopy": {"albedo": [0.10, 0.26, 0.10], "roughness": 0.8, "height": 0.08, "bevel": 0.9,
                       "noise": 0.35, "noise_scale": 22.0, "noise_color": [0.35, 0.5, 0.2],
                       "fiber": 1.2, "fiber_length": 12, "fiber_flow": "radial", "fiber_sheen": 0.4,
                       "tex": "leaf", "tex_scale": 6.0, "tex_strength": 0.6}}
    shapes = [{"type": "plane", "cx": 0.5, "cy": 0.5 + base * 0.5, "w": 1.02, "h": 1.02 - base,
               "material": "canopy", "z": 0}]
    for i in range(count):
        t = (i + 0.5) / count
        x = 0.04 + 0.92 * t + 0.03 * math.sin(i * 2.7 + seed)
        y = base + 0.02 * (i % 3)
        h = 0.16 + 0.10 * ((i * 5 + seed) % 4) / 3.0
        shapes.append({"type": "capsule", "points": [[x, y], [x + 0.004, y - h]], "width": 0.014, "material": "trunk", "z": 1 + i * 0.01})
        for k in range(3):
            shapes.append({"type": "ellipse", "cx": x + (k - 1) * 0.022, "cy": y - h - 0.01 + 0.012 * (k % 2),
                           "rx": 0.035, "ry": 0.045, "material": "canopy", "z": 2 + i * 0.01 + k * 0.002})
    return {"materials": mats, "shapes": shapes, "z": 3.0}


def city_night(horizon: float = 0.66, count: int = 20, seed: int = 5) -> dict:
    mats = {"tower": {"albedo": [0.05, 0.06, 0.10], "roughness": 0.55, "height": 0.05, "bevel": 0.3,
                      "noise": 0.15, "noise_scale": 10.0, "noise_color": [0.2, 0.22, 0.3]},
            "tower2": {"albedo": [0.08, 0.09, 0.14], "roughness": 0.5, "height": 0.05, "bevel": 0.3},
            "win_warm": {"albedo": [1.0, 0.82, 0.42], "roughness": 0.3, "height": 0.01, "bevel": 0.3,
                         "emission": [1.0, 0.78, 0.36], "emission_strength": 3.0},
            "win_cyan": {"albedo": [0.3, 0.9, 1.0], "roughness": 0.3, "height": 0.01, "bevel": 0.3,
                         "emission": [0.25, 0.85, 1.0], "emission_strength": 3.2},
            "win_pink": {"albedo": [1.0, 0.3, 0.7], "roughness": 0.3, "height": 0.01, "bevel": 0.3,
                         "emission": [1.0, 0.25, 0.65], "emission_strength": 3.0},
            "street": {"albedo": [0.06, 0.07, 0.10], "roughness": 0.15, "metallic": 0.5, "height": 0.01,
                       "bevel": 0.2, "tex": "water", "tex_scale": 3.0, "tex_strength": 0.4}}
    shapes = [{"type": "plane", "cx": 0.5, "cy": 0.5 + horizon * 0.5, "w": 1.02, "h": 1.02 - horizon,
               "material": "street", "z": 0}]
    wins = ["win_warm", "win_cyan", "win_pink"]
    for i in range(count):
        t = i / (count - 1)
        x = 0.05 + 0.90 * t
        w = 0.045 + 0.02 * ((i * 7 + seed) % 3) / 2.0
        h = 0.12 + 0.30 * ((i * 3 + seed) % 5) / 4.0
        mat = "tower" if i % 2 == 0 else "tower2"
        shapes.append({"type": "box", "cx": x, "cy": horizon - h * 0.5 + 0.005, "w": w, "h": h, "round": 0.04,
                       "material": mat, "z": 1 + i * 0.1})
        rows = int(h / 0.048)
        cols = max(2, int(w / 0.022))
        for r in range(rows):
            for c in range(cols):
                if (r * 3 + c * 5 + i) % 3 == 0:
                    continue
                shapes.append({"type": "box", "cx": x - w * 0.5 + (c + 0.5) * w / cols,
                               "cy": horizon - h + 0.02 + r * 0.044, "w": w / cols * 0.5, "h": 0.014,
                               "round": 0.2, "material": wins[(i + r + c) % 3], "z": 1.05 + i * 0.1})
    # reflections of lights on the wet street
    for i in range(10):
        x = 0.08 + 0.084 * i
        shapes.append({"type": "box", "cx": x, "cy": horizon + 0.03 + 0.02 * (i % 3), "w": 0.012, "h": 0.05 + 0.02 * (i % 4),
                       "round": 0.4, "material": wins[i % 3], "opacity": 0.35, "soft": 0.004, "z": 2.0})
    return {"materials": mats, "shapes": shapes, "z": 4.0}


def castle(cx: float = 0.5, base: float = 0.72, scale: float = 1.0) -> dict:
    s = scale
    mats = {"stone": {"albedo": [0.52, 0.50, 0.48], "roughness": 0.85, "height": 0.07, "bevel": 0.7,
                      "tex": "stone", "tex_scale": 3.0, "tex_strength": 0.7, "noise": 0.2, "noise_scale": 12.0},
            "roof": {"albedo": [0.34, 0.12, 0.11], "roughness": 0.7, "height": 0.05, "bevel": 0.6},
            "dark": {"albedo": [0.06, 0.06, 0.08], "roughness": 0.6, "height": 0.01, "bevel": 0.4},
            "hill": {"albedo": [0.14, 0.20, 0.12], "roughness": 0.9, "height": 0.06, "bevel": 0.9,
                     "noise": 0.3, "noise_scale": 10.0, "fiber": 1.0, "fiber_length": 10, "fiber_flow": "up"}}
    shapes = [{"type": "ellipse", "cx": cx, "cy": base + 0.05, "rx": 0.42 * s, "ry": 0.16 * s, "material": "hill", "z": 0}]
    towers = [(cx - 0.22 * s, 0.24 * s, 0.075 * s), (cx + 0.22 * s, 0.24 * s, 0.075 * s),
              (cx - 0.09 * s, 0.30 * s, 0.06 * s), (cx + 0.09 * s, 0.30 * s, 0.06 * s)]
    shapes.append({"type": "box", "cx": cx, "cy": base - 0.10 * s, "w": 0.30 * s, "h": 0.22 * s, "round": 0.03,
                   "material": "stone", "z": 1})
    for i, (tx, th, tw) in enumerate(towers):
        shapes.append({"type": "box", "cx": tx, "cy": base - th * 0.5, "w": tw, "h": th, "round": 0.03,
                       "material": "stone", "z": 2 + i * 0.1})
        shapes.append({"type": "polygon", "points": [[tx - tw * 0.62, base - th + 0.01],
                                                     [tx + tw * 0.62, base - th + 0.01],
                                                     [tx, base - th - 0.09 * s]], "material": "roof", "z": 2.05 + i * 0.1})
        shapes.append({"type": "box", "cx": tx, "cy": base - th * 0.55, "w": tw * 0.3, "h": 0.03, "round": 0.3,
                       "material": "dark", "z": 2.08 + i * 0.1})
    shapes.append({"type": "box", "cx": cx, "cy": base - 0.05, "w": 0.05 * s, "h": 0.10 * s, "round": 0.5,
                   "material": "dark", "z": 3})
    shapes.append({"type": "box", "cx": cx, "cy": base - 0.20 * s, "w": 0.03 * s, "h": 0.05 * s, "round": 0.3,
                   "material": "dark", "z": 3})
    return {"materials": mats, "shapes": shapes, "z": 5.0}


def sports_car(cx: float = 0.5, cy: float = 0.66, scale: float = 1.0, color: list | None = None) -> dict:
    s = scale
    col = color or [0.72, 0.06, 0.05]
    mats = {"paint": {"albedo": col, "roughness": 0.18, "metallic": 0.35, "height": 0.06, "bevel": 0.9,
                      "specular": 1.6},
            "glass": {"albedo": [0.05, 0.07, 0.09], "roughness": 0.05, "metallic": 0.5, "height": 0.02, "bevel": 0.7},
            "tyre": {"albedo": [0.04, 0.04, 0.045], "roughness": 0.85, "height": 0.04, "bevel": 0.9},
            "rim": {"albedo": [0.72, 0.74, 0.78], "roughness": 0.15, "metallic": 0.85, "height": 0.02, "bevel": 0.7},
            "lamp": {"albedo": [1.0, 0.95, 0.8], "roughness": 0.2, "height": 0.02, "bevel": 0.6,
                     "emission": [1.0, 0.92, 0.72], "emission_strength": 2.5},
            "road": {"albedo": [0.13, 0.13, 0.14], "roughness": 0.8, "height": 0.01, "bevel": 0.3,
                     "noise": 0.2, "noise_scale": 30.0, "noise_color": [0.4, 0.4, 0.42]}}
    shapes = [{"type": "plane", "cx": 0.5, "cy": cy + 0.14, "w": 1.04, "h": 0.5, "material": "road", "z": 0}]
    body = [[cx - 0.30 * s, cy + 0.01], [cx - 0.27 * s, cy - 0.055 * s], [cx - 0.10 * s, cy - 0.075 * s],
            [cx + 0.02 * s, cy - 0.115 * s], [cx + 0.16 * s, cy - 0.105 * s], [cx + 0.27 * s, cy - 0.055 * s],
            [cx + 0.30 * s, cy + 0.005], [cx + 0.26 * s, cy + 0.035], [cx - 0.26 * s, cy + 0.035]]
    shapes.append({"type": "polygon", "points": body, "material": "paint", "z": 2})
    shapes.append({"type": "polygon", "points": [[cx - 0.08 * s, cy - 0.072 * s], [cx + 0.015 * s, cy - 0.112 * s],
                                                 [cx + 0.145 * s, cy - 0.102 * s], [cx + 0.13 * s, cy - 0.070 * s]],
                   "material": "glass", "z": 3})
    for wx in (cx - 0.18 * s, cx + 0.18 * s):
        shapes.append({"type": "ellipse", "cx": wx, "cy": cy + 0.022, "rx": 0.052 * s, "ry": 0.058 * s,
                       "material": "tyre", "z": 4})
        shapes.append({"type": "ellipse", "cx": wx, "cy": cy + 0.022, "rx": 0.030 * s, "ry": 0.034 * s,
                       "material": "rim", "z": 5})
    shapes.append({"type": "ellipse", "cx": cx + 0.265 * s, "cy": cy - 0.028 * s, "rx": 0.030 * s, "ry": 0.014 * s,
                   "material": "lamp", "z": 5})
    shapes.append({"type": "ellipse", "cx": cx - 0.275 * s, "cy": cy - 0.025 * s, "rx": 0.02 * s, "ry": 0.012 * s,
                   "material": "lamp", "opacity": 0.6, "z": 5})
    # aero details: rear spoiler, side skirt, roof highlight, wheel spokes, contact shadow
    shapes.append({"type": "box", "cx": cx - 0.265 * s, "cy": cy - 0.070 * s, "w": 0.09 * s, "h": 0.012 * s,
                   "round": 0.4, "material": "paint", "z": 5.2})
    shapes.append({"type": "box", "cx": cx, "cy": cy + 0.038, "w": 0.52 * s, "h": 0.012 * s, "round": 0.5,
                   "material": "glass", "opacity": 0.55, "z": 1.5})
    shapes.append({"type": "capsule", "points": [[cx - 0.06 * s, cy - 0.100 * s], [cx + 0.12 * s, cy - 0.096 * s]],
                   "width": 0.008 * s, "material": "lamp", "opacity": 0.45, "z": 3.4})
    for wx in (cx - 0.18 * s, cx + 0.18 * s):
        for k in range(4):
            a = k * 0.7854
            shapes.append({"type": "capsule", "points": [[wx - 0.026 * s * math.cos(a), cy + 0.022 - 0.030 * s * math.sin(a)],
                                                         [wx + 0.026 * s * math.cos(a), cy + 0.022 + 0.030 * s * math.sin(a)]],
                           "width": 0.007 * s, "material": "rim", "z": 5.5})
    shapes.append({"type": "ellipse", "cx": cx, "cy": cy + 0.072, "rx": 0.32 * s, "ry": 0.028 * s,
                   "material": "tyre", "opacity": 0.45, "soft": 0.012, "z": 1.2})
    return {"materials": mats, "shapes": shapes, "z": 6.0}


def spaceship(cx: float = 0.5, cy: float = 0.5, scale: float = 1.0) -> dict:
    s = scale
    mats = {"hull": {"albedo": [0.66, 0.68, 0.72], "roughness": 0.35, "metallic": 0.6, "height": 0.05, "bevel": 0.8},
            "hull_dark": {"albedo": [0.20, 0.21, 0.25], "roughness": 0.45, "metallic": 0.5, "height": 0.04, "bevel": 0.7},
            "glow": {"albedo": [0.4, 0.8, 1.0], "roughness": 0.2, "height": 0.02, "bevel": 0.6,
                     "emission": [0.35, 0.75, 1.0], "emission_strength": 6.0},
            "engine": {"albedo": [1.0, 0.6, 0.25], "roughness": 0.2, "height": 0.02, "bevel": 0.6,
                       "emission": [1.0, 0.55, 0.2], "emission_strength": 7.0},
            "planet": {"albedo": [0.35, 0.45, 0.68], "roughness": 0.9, "height": 0.04, "bevel": 0.95,
                       "noise": 0.35, "noise_scale": 6.0, "noise_color": [0.7, 0.72, 0.8]},
            "catch": {"albedo": [1, 1, 1], "roughness": 0.1, "height": 0.0, "bevel": 0.5,
                      "emission": [1, 1, 1], "emission_strength": 8.0}}
    shapes = [{"type": "ellipse", "cx": 0.80, "cy": 0.80, "rx": 0.34 * s, "ry": 0.34 * s, "material": "planet", "z": 0},
              {"type": "ellipse", "cx": cx, "cy": cy, "rx": 0.20 * s, "ry": 0.05 * s, "angle": -18.0,
               "material": "hull", "z": 2},
              {"type": "ellipse", "cx": cx - 0.02 * s, "cy": cy - 0.02 * s, "rx": 0.09 * s, "ry": 0.028 * s,
               "angle": -18.0, "material": "hull_dark", "z": 3},
              {"type": "polygon", "points": [[cx - 0.14 * s, cy + 0.01], [cx - 0.26 * s, cy - 0.05 * s],
                                             [cx - 0.10 * s, cy - 0.02 * s]], "material": "hull_dark", "z": 3},
              {"type": "polygon", "points": [[cx - 0.12 * s, cy + 0.025], [cx - 0.22 * s, cy + 0.09 * s],
                                             [cx - 0.06 * s, cy + 0.03 * s]], "material": "hull_dark", "z": 3},
              {"type": "ellipse", "cx": cx + 0.07 * s, "cy": cy - 0.03 * s, "rx": 0.025 * s, "ry": 0.012 * s,
               "angle": -18.0, "material": "glow", "z": 4},
              {"type": "ellipse", "cx": cx + 0.20 * s, "cy": cy + 0.055 * s, "rx": 0.03 * s, "ry": 0.018 * s,
               "material": "engine", "z": 4}]
    # cockpit lights, hull panelling, wing struts, planet terminator shadow, distant stars
    for k in range(5):
        shapes.append({"type": "ellipse", "cx": cx + (0.02 + 0.022 * k) * s, "cy": cy - (0.045 + 0.006 * k) * s,
                       "rx": 0.006 * s, "ry": 0.004 * s, "material": "glow", "z": 4.2})
    for k in range(4):
        shapes.append({"type": "capsule", "points": [[cx - (0.10 - 0.02 * k) * s, cy + (0.012 + 0.012 * k) * s],
                                                     [cx + (0.10 - 0.02 * k) * s, cy + (0.004 + 0.012 * k) * s]],
                       "width": 0.004 * s, "material": "hull_dark", "z": 3.2})
    shapes.append({"type": "capsule", "points": [[cx - 0.20 * s, cy - 0.02 * s], [cx - 0.13 * s, cy + 0.03 * s]],
                   "width": 0.012 * s, "material": "hull", "z": 3.1})
    shapes.append({"type": "ellipse", "cx": 0.86, "cy": 0.86, "rx": 0.30 * s, "ry": 0.30 * s, "material": "hull_dark",
                   "opacity": 0.55, "soft": 0.05, "z": 0.5})
    for k in range(14):
        shapes.append({"type": "ellipse", "cx": 0.06 + 0.065 * ((k * 37) % 15), "cy": 0.05 + 0.055 * ((k * 53) % 11),
                       "rx": 0.0035, "ry": 0.0035, "material": "catch", "z": 0.8})
    return {"materials": mats, "shapes": shapes, "z": 7.0}


def library_interior(vanishing: float = 0.52) -> dict:
    mats = {"wall": {"albedo": [0.34, 0.26, 0.20], "roughness": 0.8, "height": 0.03, "bevel": 0.4,
                     "tex": "wood", "tex_scale": 3.0, "tex_strength": 0.6},
            "floor": {"albedo": [0.26, 0.18, 0.12], "roughness": 0.35, "height": 0.02, "bevel": 0.3,
                      "tex": "wood", "tex_scale": 2.0, "tex_strength": 0.7},
            "shelf": {"albedo": [0.22, 0.14, 0.09], "roughness": 0.7, "height": 0.04, "bevel": 0.5},
            "book_a": {"albedo": [0.55, 0.16, 0.14], "roughness": 0.7, "height": 0.03, "bevel": 0.4},
            "book_b": {"albedo": [0.16, 0.30, 0.42], "roughness": 0.7, "height": 0.03, "bevel": 0.4},
            "book_c": {"albedo": [0.62, 0.50, 0.22], "roughness": 0.7, "height": 0.03, "bevel": 0.4},
            "lamp": {"albedo": [1.0, 0.86, 0.55], "roughness": 0.2, "height": 0.02, "bevel": 0.5,
                     "emission": [1.0, 0.82, 0.5], "emission_strength": 3.5}}
    shapes = [{"type": "plane", "cx": 0.5, "cy": 0.5, "w": 1.02, "h": 1.02, "material": "wall", "z": 0},
              {"type": "plane", "cx": 0.5, "cy": 0.92, "w": 1.02, "h": 0.30, "material": "floor", "z": 1}]
    # side shelves in perspective (trapezoids narrowing toward the vanishing point)
    for side in (-1, 1):
        x_out = 0.5 + side * 0.52
        x_in = 0.5 + side * 0.18
        shapes.append({"type": "polygon", "points": [[x_out, 0.02], [x_in, 0.30], [x_in, 0.80], [x_out, 0.99]],
                       "material": "shelf", "z": 2})
        for r in range(5):
            t = r / 4.0
            y = 0.16 + 0.16 * r
            for c in range(7):
                tc = (c + 0.5) / 7.0
                x = x_out + (x_in - x_out) * tc
                bw = 0.02 + 0.03 * tc
                shapes.append({"type": "box", "cx": x, "cy": y + 0.015, "w": bw, "h": 0.05 + 0.02 * ((c + r) % 3),
                               "round": 0.2, "material": ["book_a", "book_b", "book_c"][(c + r * 2) % 3],
                               "z": 2.1 + r * 0.01})
    shapes.append({"type": "ellipse", "cx": 0.5, "cy": 0.34, "rx": 0.05, "ry": 0.07, "material": "lamp", "z": 3})
    shapes.append({"type": "box", "cx": 0.5, "cy": 0.90, "w": 0.36, "h": 0.06, "round": 0.3, "material": "floor", "z": 3})
    return {"materials": mats, "shapes": shapes, "z": 8.0}


def underwater_reef() -> dict:
    mats = {"sand": {"albedo": [0.62, 0.56, 0.42], "roughness": 0.95, "height": 0.04, "bevel": 0.9,
                     "tex": "sand", "tex_scale": 4.0, "tex_strength": 0.6, "noise": 0.2, "noise_scale": 20.0},
            "rock": {"albedo": [0.28, 0.30, 0.32], "roughness": 0.9, "height": 0.06, "bevel": 0.85,
                     "tex": "stone", "tex_scale": 3.0, "tex_strength": 0.7},
            "coral_a": {"albedo": [0.86, 0.30, 0.32], "roughness": 0.75, "height": 0.05, "bevel": 0.9,
                        "fiber": 1.2, "fiber_length": 10, "fiber_flow": "radial", "fiber_sheen": 0.3},
            "coral_b": {"albedo": [0.90, 0.62, 0.22], "roughness": 0.75, "height": 0.05, "bevel": 0.9,
                        "fiber": 1.0, "fiber_length": 9, "fiber_flow": "radial"},
            "coral_c": {"albedo": [0.42, 0.26, 0.62], "roughness": 0.75, "height": 0.05, "bevel": 0.9},
            "fish_a": {"albedo": [0.96, 0.78, 0.20], "roughness": 0.3, "height": 0.04, "bevel": 0.9},
            "fish_b": {"albedo": [0.30, 0.70, 0.90], "roughness": 0.3, "height": 0.04, "bevel": 0.9},
            "weed": {"albedo": [0.10, 0.40, 0.22], "roughness": 0.8, "height": 0.04, "bevel": 0.8,
                     "fiber": 1.5, "fiber_length": 16, "fiber_flow": "up", "fiber_sheen": 0.3},
            "ray": {"albedo": [0.7, 0.95, 1.0], "roughness": 0.5, "height": 0.0, "bevel": 0.3,
                    "emission": [0.6, 0.9, 1.0], "emission_strength": 1.2, "opacity": 0.22, "soft": 0.02}}
    shapes = [{"type": "plane", "cx": 0.5, "cy": 0.88, "w": 1.02, "h": 0.30, "material": "sand", "z": 0}]
    for i in range(7):
        shapes.append({"type": "ellipse", "cx": 0.10 + 0.13 * i, "cy": 0.82 + 0.02 * (i % 2),
                       "rx": 0.07 + 0.02 * (i % 3), "ry": 0.06 + 0.02 * ((i + 1) % 3),
                       "material": ["rock", "coral_a", "coral_b", "coral_c"][i % 4], "z": 1 + i * 0.05})
    for i in range(9):
        x = 0.12 + 0.095 * i
        h = 0.12 + 0.10 * ((i * 3) % 4) / 3.0
        shapes.append({"type": "capsule", "points": [[x, 0.86], [x + 0.01 * math.sin(i), 0.86 - h]],
                       "width": 0.02, "material": "weed", "z": 1.5 + i * 0.01})
    for i in range(8):
        fx = 0.12 + 0.10 * i
        fy = 0.30 + 0.06 * ((i * 5) % 5)
        mat = "fish_a" if i % 2 == 0 else "fish_b"
        shapes.append({"type": "ellipse", "cx": fx, "cy": fy, "rx": 0.035, "ry": 0.016, "angle": -12 + 8 * (i % 3),
                       "material": mat, "z": 3 + i * 0.01})
        shapes.append({"type": "polygon", "points": [[fx - 0.032, fy + 0.006], [fx - 0.055, fy - 0.006],
                                                     [fx - 0.055, fy + 0.018]], "material": mat, "z": 3 + i * 0.01})
    for i in range(5):
        shapes.append({"type": "polygon", "points": [[0.15 + 0.16 * i, 0.0], [0.21 + 0.16 * i, 0.0],
                                                     [0.30 + 0.15 * i, 0.95], [0.20 + 0.15 * i, 0.95]],
                       "material": "ray", "z": 5})
    return {"materials": mats, "shapes": shapes, "z": 9.0}


def anime_bust(cx: float = 0.5, cy: float = 0.45, size: float = 1.0, hair: list | None = None) -> dict:
    s = size
    hc = hair or [0.35, 0.22, 0.78]
    mats = {"skin": {"albedo": [0.98, 0.84, 0.76], "roughness": 0.5, "height": 0.05, "bevel": 0.95},
            "hair": {"albedo": hc, "roughness": 0.35, "height": 0.07, "bevel": 0.9,
                     "fiber": 1.3, "fiber_length": 18, "fiber_flow": "down", "fiber_sheen": 0.8},
            "white": {"albedo": [0.98, 0.98, 1.0], "roughness": 0.3, "height": 0.03, "bevel": 0.8},
            "iris": {"albedo": [0.20, 0.62, 0.95], "roughness": 0.15, "height": 0.03, "bevel": 0.8,
                     "emission": [0.15, 0.45, 0.8], "emission_strength": 0.6},
            "dark": {"albedo": [0.04, 0.04, 0.06], "roughness": 0.4, "height": 0.02, "bevel": 0.7},
            "catch": {"albedo": [1, 1, 1], "roughness": 0.05, "height": 0.0, "bevel": 0.5,
                      "emission": [1, 1, 1], "emission_strength": 10.0},
            "lip": {"albedo": [0.86, 0.42, 0.46], "roughness": 0.4, "height": 0.03, "bevel": 0.9},
            "cloth": {"albedo": [0.92, 0.92, 0.96], "roughness": 0.8, "height": 0.04, "bevel": 0.8}}
    shapes = [{"type": "ellipse", "cx": cx, "cy": cy + 0.26 * s, "rx": 0.26 * s, "ry": 0.16 * s, "material": "cloth", "z": 0},
              {"type": "capsule", "points": [[cx, cy + 0.16 * s], [cx, cy + 0.26 * s]], "width": 0.09 * s,
               "material": "skin", "z": 1},
              {"type": "ellipse", "cx": cx, "cy": cy, "rx": 0.20 * s, "ry": 0.23 * s, "material": "skin", "z": 2},
              {"type": "ellipse", "cx": cx, "cy": cy - 0.06 * s, "rx": 0.225 * s, "ry": 0.20 * s, "material": "hair", "z": 3},
              {"type": "capsule", "points": [[cx - 0.19 * s, cy - 0.04 * s], [cx - 0.22 * s, cy + 0.26 * s]],
               "width": 0.07 * s, "material": "hair", "z": 3.5},
              {"type": "capsule", "points": [[cx + 0.19 * s, cy - 0.04 * s], [cx + 0.22 * s, cy + 0.26 * s]],
               "width": 0.07 * s, "material": "hair", "z": 3.5}]
    for sx in (-1, 1):
        ex = cx + sx * 0.085 * s
        ey = cy + 0.02 * s
        shapes.append({"type": "ellipse", "cx": ex, "cy": ey, "rx": 0.055 * s, "ry": 0.070 * s, "material": "white", "z": 4})
        shapes.append({"type": "ellipse", "cx": ex, "cy": ey + 0.005 * s, "rx": 0.040 * s, "ry": 0.055 * s,
                       "material": "iris", "z": 5})
        shapes.append({"type": "ellipse", "cx": ex, "cy": ey + 0.008 * s, "rx": 0.018 * s, "ry": 0.028 * s,
                       "material": "dark", "z": 6})
        shapes.append({"type": "ellipse", "cx": ex - 0.014 * s, "cy": ey - 0.02 * s, "rx": 0.012 * s, "ry": 0.014 * s,
                       "material": "catch", "z": 7})
        shapes.append({"type": "capsule", "points": [[ex - 0.055 * s, ey - 0.035 * s], [ex, ey - 0.062 * s],
                                                     [ex + 0.055 * s, ey - 0.035 * s]], "width": 0.012 * s,
                       "material": "dark", "z": 7.5})
    shapes.append({"type": "capsule", "points": [[cx - 0.02 * s, cy + 0.10 * s], [cx + 0.02 * s, cy + 0.10 * s]],
                   "width": 0.012 * s, "material": "lip", "z": 5})
    shapes.append({"type": "capsule", "points": [[cx, cy + 0.03 * s], [cx, cy + 0.075 * s]], "width": 0.006 * s,
                   "material": "dark", "opacity": 0.5, "z": 5})
    # eyebrows, blush, fringe strands, long side locks, hair highlight, neck shadow
    mats["blush"] = {"albedo": [0.98, 0.62, 0.66], "roughness": 0.6, "height": 0.02, "bevel": 0.9, "opacity": 0.45,
                     "soft": 0.01}
    mats["hair_hi"] = {"albedo": [0.75, 0.65, 0.98], "roughness": 0.25, "height": 0.02, "bevel": 0.8, "opacity": 0.55}
    for sx in (-1, 1):
        ex = cx + sx * 0.085 * s
        shapes.append({"type": "capsule", "points": [[ex - 0.05 * s, cy - 0.075 * s], [ex + 0.045 * s, cy - 0.085 * s]],
                       "width": 0.010 * s, "material": "dark", "z": 7.8})
        shapes.append({"type": "ellipse", "cx": cx + sx * 0.115 * s, "cy": cy + 0.075 * s, "rx": 0.035 * s,
                       "ry": 0.022 * s, "material": "blush", "z": 3.8})
        for k in range(3):
            shapes.append({"type": "capsule", "points": [[cx + sx * (0.15 + 0.03 * k) * s, cy - 0.02 * s],
                                                         [cx + sx * (0.19 + 0.025 * k) * s, cy + 0.30 * s]],
                           "width": 0.030 * s, "material": "hair", "z": 3.6})
    for k in range(5):
        fx = cx - 0.14 * s + k * 0.07 * s
        shapes.append({"type": "capsule", "points": [[fx, cy - 0.14 * s], [fx + 0.02 * s, cy - 0.03 * s - 0.02 * s * (k % 2)]],
                       "width": 0.032 * s, "material": "hair", "z": 3.8})
    shapes.append({"type": "capsule", "points": [[cx - 0.13 * s, cy - 0.13 * s], [cx + 0.12 * s, cy - 0.15 * s]],
                   "width": 0.012 * s, "material": "hair_hi", "z": 3.9})
    shapes.append({"type": "ellipse", "cx": cx, "cy": cy + 0.19 * s, "rx": 0.06 * s, "ry": 0.03 * s,
                   "material": "dark", "opacity": 0.25, "soft": 0.02, "z": 1.2})
    return {"materials": mats, "shapes": shapes, "z": 10.0}


def dog_bust(cx: float = 0.5, cy: float = 0.52, size: float = 1.0, coat: list | None = None) -> dict:
    s = size
    c = coat or [0.62, 0.42, 0.24]
    mats = {"fur": {"albedo": c, "roughness": 0.92, "height": 0.05, "bevel": 0.93, "noise": 0.3, "noise_scale": 90.0,
                    "noise_color": [0.4, 0.25, 0.12], "fiber": 1.5, "fiber_length": 14, "fiber_flow": "radial",
                    "fiber_sheen": 0.5},
            "fur_light": {"albedo": [0.88, 0.76, 0.58], "roughness": 0.9, "height": 0.045, "bevel": 0.9,
                          "fiber": 1.3, "fiber_length": 13, "fiber_flow": "down", "fiber_sheen": 0.5},
            "nose": {"albedo": [0.08, 0.07, 0.07], "roughness": 0.3, "height": 0.05, "bevel": 0.9, "specular": 1.6},
            "eye": {"albedo": [0.10, 0.06, 0.03], "roughness": 0.12, "height": 0.03, "bevel": 0.8, "specular": 2.0},
            "catch": {"albedo": [1, 1, 1], "roughness": 0.05, "height": 0.0, "bevel": 0.5,
                      "emission": [1, 0.98, 0.9], "emission_strength": 9.0},
            "mouth": {"albedo": [0.16, 0.07, 0.07], "roughness": 0.5, "height": 0.02, "bevel": 0.7},
            "ear_in": {"albedo": [0.60, 0.36, 0.34], "roughness": 0.8, "height": 0.03, "bevel": 0.85}}
    shapes = [{"type": "ellipse", "cx": cx, "cy": cy + 0.28 * s, "rx": 0.26 * s, "ry": 0.20 * s, "material": "fur", "z": 0},
              {"type": "ellipse", "cx": cx, "cy": cy + 0.18 * s, "rx": 0.14 * s, "ry": 0.12 * s, "material": "fur_light", "z": 1},
              {"type": "ellipse", "cx": cx, "cy": cy, "rx": 0.20 * s, "ry": 0.18 * s, "material": "fur", "z": 2}]
    for sx in (-1, 1):
        shapes.append({"type": "polygon", "points": [[cx + sx * 0.17 * s, cy - 0.13 * s], [cx + sx * 0.21 * s, cy - 0.34 * s],
                                                     [cx + sx * 0.06 * s, cy - 0.17 * s]], "material": "fur", "z": 1.5})
        shapes.append({"type": "polygon", "points": [[cx + sx * 0.165 * s, cy - 0.145 * s], [cx + sx * 0.19 * s, cy - 0.30 * s],
                                                     [cx + sx * 0.09 * s, cy - 0.17 * s]], "material": "ear_in", "z": 1.6})
    shapes.append({"type": "ellipse", "cx": cx, "cy": cy + 0.075 * s, "rx": 0.085 * s, "ry": 0.065 * s,
                   "material": "fur_light", "z": 3})
    shapes.append({"type": "ellipse", "cx": cx, "cy": cy + 0.035 * s, "rx": 0.045 * s, "ry": 0.032 * s, "material": "nose", "z": 4})
    shapes.append({"type": "capsule", "points": [[cx, cy + 0.065 * s], [cx, cy + 0.10 * s]], "width": 0.008 * s,
                   "material": "mouth", "z": 3.5})
    shapes.append({"type": "capsule", "points": [[cx, cy + 0.10 * s], [cx - 0.035 * s, cy + 0.115 * s]], "width": 0.009 * s,
                   "material": "mouth", "z": 3.5})
    shapes.append({"type": "capsule", "points": [[cx, cy + 0.10 * s], [cx + 0.035 * s, cy + 0.115 * s]], "width": 0.009 * s,
                   "material": "mouth", "z": 3.5})
    for sx in (-1, 1):
        ex = cx + sx * 0.085 * s
        ey = cy - 0.035 * s
        shapes.append({"type": "ellipse", "cx": ex, "cy": ey, "rx": 0.030 * s, "ry": 0.028 * s, "material": "eye", "z": 4})
        shapes.append({"type": "ellipse", "cx": ex - 0.008 * s, "cy": ey - 0.008 * s, "rx": 0.008 * s, "ry": 0.008 * s,
                       "material": "catch", "z": 5})
        shapes.append({"type": "capsule", "points": [[ex - 0.032 * s, ey - 0.036 * s], [ex + 0.030 * s, ey - 0.040 * s]],
                       "width": 0.008 * s, "material": "fur", "z": 4.5})
        # whiskers
        for k in range(3):
            shapes.append({"type": "capsule", "points": [[cx + sx * 0.055 * s, cy + 0.075 * s],
                                                         [cx + sx * (0.20 + 0.02 * k) * s, cy + (0.06 + 0.025 * k) * s]],
                           "width": 0.003 * s, "material": "fur_light", "z": 5.5})
        # cheek fur strokes
        for k in range(2):
            shapes.append({"type": "capsule", "points": [[cx + sx * 0.15 * s, cy + (0.04 + 0.04 * k) * s],
                                                         [cx + sx * 0.21 * s, cy + (0.06 + 0.045 * k) * s]],
                           "width": 0.018 * s, "material": "fur_light", "z": 2.5})
    # tongue, collar and tag
    mats["tongue"] = {"albedo": [0.86, 0.42, 0.44], "roughness": 0.4, "height": 0.03, "bevel": 0.9}
    mats["collar"] = {"albedo": [0.62, 0.10, 0.10], "roughness": 0.6, "height": 0.04, "bevel": 0.8}
    mats["tag"] = {"albedo": [0.90, 0.76, 0.30], "roughness": 0.25, "metallic": 0.8, "height": 0.02, "bevel": 0.7}
    shapes.append({"type": "ellipse", "cx": cx, "cy": cy + 0.118 * s, "rx": 0.022 * s, "ry": 0.018 * s,
                   "material": "tongue", "z": 3.6})
    shapes.append({"type": "box", "cx": cx, "cy": cy + 0.185 * s, "w": 0.22 * s, "h": 0.030 * s, "round": 0.5,
                   "material": "collar", "z": 3.2})
    shapes.append({"type": "ellipse", "cx": cx, "cy": cy + 0.225 * s, "rx": 0.022 * s, "ry": 0.022 * s,
                   "material": "tag", "z": 3.3})
    return {"materials": mats, "shapes": shapes, "z": 11.0}
