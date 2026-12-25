"""Continuous-field 2D "photoreal" renderer — the default image path of ZERO-IMAGE.

Why not polygon painting: flat vector layers read as "SVG".  Why not a 3D engine: the user wants
2D images, not a Blender-like scene.  The middle ground that produces photographic-looking 2D
images is **2D but lit**: every visible thing is described as a smooth *field* (height, coverage,
albedo, roughness, emission) and shaded as a surface under light.

A scene is a JSON-serialisable dict (see ``validate_field_scene``): a list of ``shapes``
(ellipse / capsule / polygon / box in 2D with a signed distance, extrude height, bevel) plus
optional ``noise`` fields and a list of ``lights``.  For each shape the renderer computes an
analytic 2D signed distance field (SDF), builds a height field by rounding the profile
(``h = max_h * sqrt(1 - (1 - clamp(d/thickness))^2)`` type bevel), derives the normal, and shades
with:

* directional (key/rim) and point lights, Lambert diffuse + Blinn/GGX specular, Fresnel rim;
* **cast shadows** from the height field toward each light (ray-marched in 2D over the field);
* **ambient occlusion** (local height difference around each pixel);
* albedo micro-detail (multi-octave value noise, per-material scale/amount/colour);
* environment gradient reflection for smooth/metallic materials;
* depth of field (blur by a per-shape depth layer), soft edges, fog/haze, bloom, filmic tone map,
  vignette and grain.

Everything is NumPy + Pillow on the CPU.  No photo, no reference image, no GPU, no learned model.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

MAX_SIDE = 1024
MAX_SHAPES = 220
SHAPE_TYPES = ("ellipse", "capsule", "polygon", "box", "plane", "noise")

DEFAULT_MAT = {"albedo": [0.7, 0.7, 0.7], "roughness": 0.5, "metallic": 0.0, "height": 0.03, "bevel": 0.6,
               "opacity": 1.0, "emission": [0.0, 0.0, 0.0], "emission_strength": 0.0,
               "noise": 0.0, "noise_scale": 8.0, "noise_color": [1.0, 1.0, 1.0],
               "specular": 1.0, "sheen": 0.0, "depth": 0.0, "blur": 0.0,
               "fiber": 0.0, "fiber_length": 14.0, "fiber_width": 1.0, "fiber_flow": "radial",
               "fiber_origin": [0.5, 0.5], "fiber_tint": [1.0, 1.0, 1.0], "fiber_sheen": 0.5,
               "tex": "", "tex_scale": 3.0, "tex_strength": 0.6, "tex_seed": 0,
               "bump": 1.0, "sss": 0.0}


class FieldError(ValueError):
    """Raised when a field scene is invalid."""


def _c3(v, name: str) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise FieldError(f"{name} must be [r,g,b]")
    out = [float(x) for x in v]
    if not all(math.isfinite(x) for x in out):
        raise FieldError(f"{name} must be finite")
    return out


def _num(v, name: str, lo: float = -1e9, hi: float = 1e9) -> float:
    try:
        x = float(v)
    except Exception as exc:  # noqa: BLE001
        raise FieldError(f"{name} must be a number") from exc
    if not math.isfinite(x) or x < lo or x > hi:
        raise FieldError(f"{name} must be in [{lo}, {hi}]")
    return x


def _material(name: str, m: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(DEFAULT_MAT)
    if m:
        if not isinstance(m, dict):
            raise FieldError(f"material {name!r} must be an object")
        for k in DEFAULT_MAT:
            if k in m:
                out[k] = m[k]
    for k in ("albedo", "emission", "noise_color"):
        out[k] = _c3(out[k], f"material {name}.{k}")
    out["roughness"] = float(np.clip(_num(out["roughness"], f"{name}.roughness"), 0.03, 1.0))
    out["metallic"] = float(np.clip(_num(out["metallic"], f"{name}.metallic"), 0.0, 1.0))
    out["height"] = _num(out["height"], f"{name}.height", 0.0, 1.0)
    out["bevel"] = float(np.clip(_num(out["bevel"], f"{name}.bevel"), 0.0, 1.0))
    out["opacity"] = float(np.clip(_num(out["opacity"], f"{name}.opacity"), 0.0, 1.0))
    out["emission_strength"] = _num(out["emission_strength"], f"{name}.emission_strength", 0.0, 50.0)
    out["noise"] = float(np.clip(_num(out["noise"], f"{name}.noise"), 0.0, 1.0))
    out["noise_scale"] = _num(out["noise_scale"], f"{name}.noise_scale", 0.1, 200.0)
    out["specular"] = float(np.clip(_num(out["specular"], f"{name}.specular"), 0.0, 3.0))
    out["sheen"] = float(np.clip(_num(out["sheen"], f"{name}.sheen"), 0.0, 2.0))
    out["depth"] = _num(out["depth"], f"{name}.depth", -10.0, 10.0)
    out["blur"] = _num(out["blur"], f"{name}.blur", 0.0, 60.0)
    out["fiber"] = float(np.clip(_num(out["fiber"], f"{name}.fiber"), 0.0, 6.0))
    out["fiber_length"] = _num(out["fiber_length"], f"{name}.fiber_length", 2.0, 64.0)
    out["fiber_width"] = float(np.clip(_num(out["fiber_width"], f"{name}.fiber_width"), 0.5, 4.0))
    out["fiber_flow"] = str(out["fiber_flow"])[:24]
    org = out["fiber_origin"]
    if not isinstance(org, (list, tuple)) or len(org) != 2:
        org = [0.5, 0.5]
    out["fiber_origin"] = [_num(org[0], f"{name}.fiber_origin"), _num(org[1], f"{name}.fiber_origin")]
    out["fiber_tint"] = _c3(out["fiber_tint"], f"material {name}.fiber_tint")
    out["fiber_sheen"] = float(np.clip(_num(out["fiber_sheen"], f"{name}.fiber_sheen"), 0.0, 3.0))
    out["tex"] = str(out.get("tex", "") or "").strip().lower()[:16]
    out["tex_scale"] = _num(out.get("tex_scale", 3.0), f"{name}.tex_scale", 0.2, 40.0)
    out["tex_strength"] = float(np.clip(_num(out.get("tex_strength", 0.6), f"{name}.tex_strength"), 0.0, 1.5))
    out["tex_seed"] = int(_num(out.get("tex_seed", 0), f"{name}.tex_seed", 0, 9999))
    out["bump"] = float(np.clip(_num(out.get("bump", 1.0), f"{name}.bump"), 0.0, 6.0))
    out["sss"] = float(np.clip(_num(out.get("sss", 0.0), f"{name}.sss"), 0.0, 1.0))
    return out


def _validate_shape(i: int, s: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(s, dict):
        raise FieldError(f"shape {i} must be an object")
    typ = str(s.get("type", "ellipse")).lower()
    if typ not in SHAPE_TYPES:
        raise FieldError(f"shape {i}: unknown type {typ!r} (use {', '.join(SHAPE_TYPES)})")
    out: dict[str, Any] = {"id": str(s.get("id") or f"shape{i}")[:48], "type": typ,
                           "material": str(s.get("material") or "default"),
                           "opacity": float(np.clip(_num(s.get("opacity", 1.0), f"shape {i}.opacity"), 0.0, 1.0)),
                           "soft": _num(s.get("soft", 0.0), f"shape {i}.soft", 0.0, 0.5),
                           "angle": _num(s.get("angle", 0.0), f"shape {i}.angle"),
                           "z": _num(s.get("z", float(i)), f"shape {i}.z")}
    if typ == "ellipse":
        out.update({"cx": _num(s.get("cx", 0.5), f"shape {i}.cx"), "cy": _num(s.get("cy", 0.5), f"shape {i}.cy"),
                    "rx": _num(s.get("rx", 0.1), f"shape {i}.rx", 1e-4, 4.0),
                    "ry": _num(s.get("ry", 0.1), f"shape {i}.ry", 1e-4, 4.0)})
    elif typ == "box":
        out.update({"cx": _num(s.get("cx", 0.5), f"shape {i}.cx"), "cy": _num(s.get("cy", 0.5), f"shape {i}.cy"),
                    "w": _num(s.get("w", 0.2), f"shape {i}.w", 1e-4, 4.0),
                    "h": _num(s.get("h", 0.2), f"shape {i}.h", 1e-4, 4.0),
                    "round": _num(s.get("round", 0.0), f"shape {i}.round", 0.0, 1.0)})
    elif typ == "capsule":
        pts = s.get("points")
        if not isinstance(pts, (list, tuple)) or len(pts) < 2:
            raise FieldError(f"shape {i}: capsule needs points [[x,y],...] (>=2)")
        out["points"] = [[_num(p[0], f"shape {i}.points"), _num(p[1], f"shape {i}.points")] for p in pts[:64]]
        out["width"] = _num(s.get("width", 0.02), f"shape {i}.width", 1e-4, 2.0)
        out["closed"] = bool(s.get("closed", False))
    elif typ == "polygon":
        pts = s.get("points")
        if not isinstance(pts, (list, tuple)) or len(pts) < 3:
            raise FieldError(f"shape {i}: polygon needs points [[x,y],...] (>=3)")
        out["points"] = [[_num(p[0], f"shape {i}.points"), _num(p[1], f"shape {i}.points")] for p in pts[:512]]
    elif typ == "plane":
        out.update({"cx": _num(s.get("cx", 0.5), f"shape {i}.cx"), "cy": _num(s.get("cy", 0.5), f"shape {i}.cy"),
                    "w": _num(s.get("w", 2.0), f"shape {i}.w", 1e-4, 8.0),
                    "h": _num(s.get("h", 2.0), f"shape {i}.h", 1e-4, 8.0)})
    elif typ == "noise":
        out.update({"scale": _num(s.get("scale", 6.0), f"shape {i}.scale", 0.05, 200.0),
                    "octaves": int(np.clip(int(s.get("octaves", 5)), 1, 8)),
                    "amount": _num(s.get("amount", 0.2), f"shape {i}.amount", 0.0, 2.0),
                    "seed": _num(s.get("seed", 0.0), f"shape {i}.seed"),
                    "contrast": _num(s.get("contrast", 1.0), f"shape {i}.contrast", 0.1, 8.0),
                    "mask": s.get("mask")})
    return out


def validate_field_scene(scene: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(scene, dict):
        raise FieldError("scene must be an object")
    W = int(np.clip(int(scene.get("width", 512)), 32, MAX_SIDE))
    H = int(np.clip(int(scene.get("height", 384)), 32, MAX_SIDE))
    bg = scene.get("background") or {"type": "linear", "colors": [[0.05, 0.06, 0.10], [0.25, 0.22, 0.20]]}
    if not isinstance(bg, dict):
        raise FieldError("background must be an object")
    btype = str(bg.get("type", "linear")).lower()
    if btype not in ("solid", "linear", "radial", "asset_sky"):
        raise FieldError("background.type must be solid, linear, radial or asset_sky")
    mats_in = scene.get("materials") or {}
    if not isinstance(mats_in, dict):
        raise FieldError("materials must be an object")
    materials = {"default": _material("default", {})}
    for k, v in mats_in.items():
        materials[str(k)] = _material(str(k), v)
    shapes_in = scene.get("shapes") or []
    if not isinstance(shapes_in, list) or len(shapes_in) > MAX_SHAPES:
        raise FieldError(f"shapes must be a list of at most {MAX_SHAPES} items")
    shapes = [_validate_shape(i, s) for i, s in enumerate(shapes_in)]
    for s in shapes:
        if s["material"] not in materials:
            raise FieldError(f"shape {s['id']}: unknown material {s['material']!r}")
    lights = []
    for i, li in enumerate(scene.get("lights") or []):
        if not isinstance(li, dict):
            raise FieldError(f"light {i} must be an object")
        typ = str(li.get("type", "directional")).lower()
        if typ not in ("directional", "point", "ambient"):
            raise FieldError(f"light {i}: type must be directional, point or ambient")
        L = {"type": typ, "color": _c3(li.get("color", [1.0, 0.96, 0.9]), f"light {i}.color"),
             "intensity": _num(li.get("intensity", 2.5), f"light {i}.intensity", 0.0, 100.0)}
        if typ == "directional":
            L["direction"] = [_num(c, f"light {i}.direction") for c in (li.get("direction") or [-0.5, -0.6, -0.5])][:3]
            if len(L["direction"]) != 3:
                raise FieldError(f"light {i}.direction must be [x,y,z] (x right, y down on screen, z toward viewer)")
        elif typ == "point":
            L["position"] = [_num(li.get("position", [0.5, 0.4])[0], f"light {i}.position"),
                             _num(li.get("position", [0.5, 0.4])[1], f"light {i}.position")]
            L["height"] = _num(li.get("height", 0.35), f"light {i}.height", -5.0, 5.0)
            L["radius"] = _num(li.get("radius", 0.15), f"light {i}.radius", 0.0, 5.0)
        lights.append(L)
    post = scene.get("post") or {}
    if not isinstance(post, dict):
        raise FieldError("post must be an object")
    p = {"exposure": float(np.clip(_num(post.get("exposure", 1.0), "post.exposure", 0.05, 16.0), 0.05, 16.0)),
         "contrast": float(np.clip(_num(post.get("contrast", 1.0), "post.contrast", 0.1, 4.0), 0.1, 4.0)),
         "saturation": float(np.clip(_num(post.get("saturation", 1.05), "post.saturation", 0.0, 3.0), 0.0, 3.0)),
         "temperature": float(np.clip(_num(post.get("temperature", 0.0), "post.temperature", -1.0, 1.0), -1.0, 1.0)),
         "bloom": float(np.clip(_num(post.get("bloom", 0.15), "post.bloom", 0.0, 2.0), 0.0, 2.0)),
         "bloom_threshold": float(np.clip(_num(post.get("bloom_threshold", 0.75), "post.bloom_threshold", 0.0, 2.0), 0.0, 2.0)),
         "vignette": float(np.clip(_num(post.get("vignette", 0.25), "post.vignette", 0.0, 1.0), 0.0, 1.0)),
         "grain": float(np.clip(_num(post.get("grain", 0.012), "post.grain", 0.0, 0.2), 0.0, 0.2)),
         "dof": float(np.clip(_num(post.get("dof", 0.0), "post.dof", 0.0, 1.0), 0.0, 1.0)),
         "fog": float(np.clip(_num(post.get("fog", 0.0), "post.fog", 0.0, 1.0), 0.0, 1.0)),
         "fog_color": _c3(post.get("fog_color", [0.75, 0.80, 0.88]), "post.fog_color"),
         "camera": bool(post.get("camera", False)),
         "camera_cfg": post.get("camera") if isinstance(post.get("camera"), dict) else {}}
    render = {"aa": int(np.clip(int((scene.get("render") or {}).get("aa", 1)), 1, 3)),
              "soft_shadows": bool((scene.get("render") or {}).get("soft_shadows", True)),
              "shadow_steps": int(np.clip(int((scene.get("render") or {}).get("shadow_steps", 24)), 4, 96))}
    return {"name": str(scene.get("name", "field scene"))[:120], "width": W, "height": H, "background": bg,
            "materials": materials, "shapes": shapes, "lights": lights, "post": p, "render": render}


# ============================================================================== noise
def _hash2(ix, iy, seed: float = 0.0):
    h = np.sin(ix * 127.1 + iy * 311.7 + seed * 13.37) * 43758.5453123
    return (h - np.floor(h)).astype(np.float32)


def _vnoise2(x: np.ndarray, y: np.ndarray, seed: float = 0.0) -> np.ndarray:
    flx, fly = np.floor(x), np.floor(y)
    fx, fy = x - flx, y - fly
    u = fx * fx * (3.0 - 2.0 * fx)
    v = fy * fy * (3.0 - 2.0 * fy)
    a = _hash2(flx, fly, seed)
    b = _hash2(flx + 1, fly, seed)
    c = _hash2(flx, fly + 1, seed)
    d = _hash2(flx + 1, fly + 1, seed)
    return (a * (1 - u) * (1 - v) + b * u * (1 - v) + c * (1 - u) * v + d * u * v).astype(np.float32)


def fbm2(x: np.ndarray, y: np.ndarray, octaves: int = 5, seed: float = 0.0, gain: float = 0.5, lac: float = 2.0) -> np.ndarray:
    amp, tot, norm = 1.0, np.zeros(np.broadcast(x, y).shape, np.float32), 0.0
    fx, fy = x.astype(np.float32), y.astype(np.float32)
    for k in range(max(1, int(octaves))):
        tot += amp * _vnoise2(fx, fy, seed + k * 7.31)
        norm += amp
        amp *= gain
        fx = fx * lac
        fy = fy * lac
    return tot / max(norm, 1e-6)


# ============================================================================== 2D SDFs (normalised units)
def _sdf_ellipse(xx, yy, cx, cy, rx, ry, angle):
    dx, dy = xx - cx, yy - cy
    if angle:
        a = math.radians(angle)
        c, s = math.cos(a), math.sin(a)
        u, v = dx * c + dy * s, -dx * s + dy * c
    else:
        u, v = dx, dy
    # first-order distance approximation (good for moderate eccentricity)
    k0 = np.sqrt((u / rx) ** 2 + (v / ry) ** 2)
    k1 = np.sqrt((u / (rx * rx)) ** 2 + (v / (ry * ry)) ** 2)
    return np.where(k1 > 1e-9, k0 * (k0 - 1.0) / np.maximum(k1, 1e-9), -min(rx, ry))


def _sdf_box(xx, yy, cx, cy, w, h, angle, rnd=0.0):
    dx, dy = xx - cx, yy - cy
    if angle:
        a = math.radians(angle)
        c, s = math.cos(a), math.sin(a)
        u, v = dx * c + dy * s, -dx * s + dy * c
    else:
        u, v = dx, dy
    qx = np.abs(u) - (w * 0.5 - rnd)
    qy = np.abs(v) - (h * 0.5 - rnd)
    outside = np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2)
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside - rnd


def _sdf_capsule(xx, yy, pts, width, closed):
    best = np.full(xx.shape, 1e9, np.float32)
    n = len(pts)
    segs = n if closed else n - 1
    hw = width * 0.5
    for k in range(segs):
        ax, ay = pts[k]
        bx, by = pts[(k + 1) % n]
        # point-segment distance
        vx, vy = bx - ax, by - ay
        L2 = vx * vx + vy * vy
        if L2 < 1e-12:
            continue
        t = np.clip(((xx - ax) * vx + (yy - ay) * vy) / L2, 0.0, 1.0)
        px = ax + t * vx
        py = ay + t * vy
        d = np.sqrt((xx - px) ** 2 + (yy - py) ** 2) - hw
        best = np.minimum(best, d)
    return best


def _poly_inside(xx, yy, pts) -> np.ndarray:
    """Vectorised even-odd point-in-polygon test."""
    inside = np.zeros(xx.shape, bool)
    n = len(pts)
    for k in range(n):
        x1, y1 = pts[k]
        x2, y2 = pts[(k + 1) % n]
        cond = (y1 > yy) != (y2 > yy)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (x2 - x1) * (yy - y1) / (y2 - y1 + 1e-12) + x1
        inside ^= cond & (xx < xint)
    return inside


def _poly_edge_dist(xx, yy, pts) -> np.ndarray:
    n = len(pts)
    best = np.full(xx.shape, 1e9, np.float32)
    for k in range(n):
        ax, ay = pts[k]
        bx, by = pts[(k + 1) % n]
        vx, vy = bx - ax, by - ay
        L2 = vx * vx + vy * vy
        if L2 < 1e-12:
            continue
        t = np.clip(((xx - ax) * vx + (yy - ay) * vy) / L2, 0.0, 1.0)
        d = np.sqrt((xx - (ax + t * vx)) ** 2 + (yy - (ay + t * vy)) ** 2)
        best = np.minimum(best, d)
    return best


def _poly_sdf(xx, yy, pts) -> np.ndarray:
    d = _poly_edge_dist(xx, yy, pts)
    return np.where(_poly_inside(xx, yy, pts), -d, d).astype(np.float32)



def _shape_bbox(s: dict) -> tuple:
    """Conservative normalised bounding box (x0, y0, x1, y1) of a shape."""
    t = s["type"]
    if t == "ellipse":
        if abs(float(s.get("angle", 0.0))) > 1e-6:
            r = max(s["rx"], s["ry"])
            return s["cx"] - r, s["cy"] - r, s["cx"] + r, s["cy"] + r
        return s["cx"] - s["rx"], s["cy"] - s["ry"], s["cx"] + s["rx"], s["cy"] + s["ry"]
    if t in ("box", "plane"):
        hw, hh = s["w"] * 0.5, s["h"] * 0.5
        a = math.radians(float(s.get("angle", 0.0)))
        c, sn = abs(math.cos(a)), abs(math.sin(a))
        ex, ey = c * hw + sn * hh, sn * hw + c * hh
        return s["cx"] - ex, s["cy"] - ey, s["cx"] + ex, s["cy"] + ey
    if t == "capsule":
        pts = s["points"]
        hw = s["width"] * 0.5
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        return min(xs) - hw, min(ys) - hw, max(xs) + hw, max(ys) + hw
    if t == "polygon":
        pts = s["points"]
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        return min(xs), min(ys), max(xs), max(ys)
    return 0.0, 0.0, 1.0, 1.0


# ============================================================================== renderer

def _s2l(c):
    """sRGB-authored colour (LLM-facing 0..1) → linear light."""
    a = np.asarray(c, np.float32)
    a = np.clip(a, 0.0, 1.0)
    return np.where(a <= 0.04045, a / 12.92, np.power((a + 0.055) / 1.055, 2.4)).astype(np.float32)


def _tonemap(x):
    """Identity below 0.70, soft exponential shoulder above (keeps authored colours faithful)."""
    x = np.clip(x, 0.0, None)
    return np.where(x <= 0.70, x, 0.70 + 0.30 * (1.0 - np.exp(-(x - 0.70) / 0.30))).astype(np.float32)


def _bg_field(bg: dict[str, Any], xx, yy) -> np.ndarray:
    typ = str(bg.get("type", "linear")).lower()
    if typ == "solid":
        return np.broadcast_to(_s2l(_c3(bg.get("color", [0.1, 0.1, 0.1]), "bg.color")),
                               xx.shape + (3,)).copy()
    if typ == "asset_sky":
        top = _s2l(_c3(bg.get("top", [0.08, 0.16, 0.40]), "bg.top"))
        mid = _s2l(_c3(bg.get("mid", [0.55, 0.55, 0.62]), "bg.mid"))
        low = _s2l(_c3(bg.get("low", [0.95, 0.70, 0.45]), "bg.low"))
        horizon = float(bg.get("horizon", 0.62))
        t = np.clip(yy / max(horizon, 1e-4), 0.0, 1.0)
        a = np.clip(t / 0.55, 0.0, 1.0)[..., None]
        b = np.clip((t - 0.55) / 0.45, 0.0, 1.0)[..., None]
        col = top * (1 - a) + mid * a
        col = col * (1 - b) + low * b
        # sun glow
        sun = bg.get("sun")
        if sun:
            sx, sy = float(sun[0]), float(sun[1])
            sr = float(bg.get("sun_radius", 0.06))
            sc = _s2l(_c3(bg.get("sun_color", [1.0, 0.85, 0.55]), "bg.sun_color"))
            d2 = ((xx - sx) ** 2 + ((yy - sy) * (xx.shape[1] / xx.shape[0])) ** 2 * 0.15)
            glow = np.exp(-d2 / max(sr * sr * 12.0, 1e-6)) * 0.55 + np.exp(-d2 / max(sr * sr, 1e-6)) * 1.0
            col = col + glow[..., None] * sc
        # clouds
        cc = float(bg.get("clouds", 0.0))
        if cc > 0:
            n = fbm2(xx * 4.0 + 3.1, yy * 9.0, 5, 1.7)
            band = np.clip((horizon - yy) / 0.35, 0.0, 1.0)
            mask = np.clip((n - 0.5) * 3.0, 0.0, 1.0) * band * cc
            ccol = _s2l(_c3(bg.get("cloud_color", [1.0, 0.95, 0.9]), "bg.cloud_color"))
            col = col * (1 - mask[..., None]) + ccol * mask[..., None]
        return col.astype(np.float32)
    stops = bg.get("colors") or [[0, 0, 0], [1, 1, 1]]
    sc = [_s2l(_c3(c, "bg.colors")) for c in stops]
    if typ == "linear":
        p0 = bg.get("p0", [0.5, 0.0]); p1 = bg.get("p1", [0.5, 1.0])
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        den = dx * dx + dy * dy
        t = ((xx - p0[0]) * dx + (yy - p0[1]) * dy) / max(den, 1e-9) if den > 1e-12 else np.zeros_like(xx)
    else:
        c = bg.get("center", [0.5, 0.5]); r = bg.get("radii", [0.7, 0.7])
        t = np.sqrt(((xx - c[0]) / max(r[0], 1e-4)) ** 2 + ((yy - c[1]) / max(r[1], 1e-4)) ** 2)
    t = np.clip(t, 0.0, 1.0)
    if len(sc) == 1:
        return np.broadcast_to(np.asarray(sc[0], np.float32), xx.shape + (3,)).copy()
    pos = t * (len(sc) - 1)
    i0 = np.minimum(np.floor(pos).astype(np.int32), len(sc) - 2)
    f = (pos - i0)[..., None]
    out = np.zeros(xx.shape + (3,), np.float32)
    for k in range(len(sc) - 1):
        m = i0 == k
        if m.any():
            out[m] = np.asarray(sc[k], np.float32) * (1 - f[m]) + np.asarray(sc[k + 1], np.float32) * f[m]
    return out



def _env_colors(bg: dict[str, Any]):
    """Two colours (upper, lower) describing the environment for cheap reflections."""
    typ = str(bg.get("type", "linear")).lower()
    if typ == "asset_sky":
        return (_s2l(_c3(bg.get("top", [0.08, 0.16, 0.40]), "env.top")),
                _s2l(_c3(bg.get("low", [0.95, 0.70, 0.45]), "env.low")))
    cols = bg.get("colors") or [[0.1, 0.1, 0.1], [0.3, 0.3, 0.3]]
    return (_s2l(_c3(cols[0], "env.c0")), _s2l(_c3(cols[-1], "env.c1")))


def _blur2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.05:
        return arr
    try:
        import cv2  # type: ignore
        return cv2.GaussianBlur(arr, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma), borderType=cv2.BORDER_REPLICATE)
    except Exception:  # noqa: BLE001
        r = max(1, int(sigma * 3))
        x = np.arange(-r, r + 1, dtype=np.float32)
        k = np.exp(-(x * x) / (2 * sigma * sigma)); k /= k.sum()
        pad = np.pad(arr, [(r, r), (0, 0)] + [(0, 0)] * (arr.ndim - 2), mode="edge")
        acc = np.zeros_like(arr)
        for i, w in enumerate(k):
            acc += w * pad[i:i + arr.shape[0]]
        pad = np.pad(acc, [(0, 0), (r, r)] + [(0, 0)] * (acc.ndim - 2), mode="edge")
        out = np.zeros_like(arr)
        for i, w in enumerate(k):
            out += w * pad[:, i:i + arr.shape[1]]
        return out


def render_field(scene: dict[str, Any], *, quality: str | None = None, width: int | None = None,
                 height: int | None = None, seed: int = 0) -> tuple[Image.Image, dict[str, Any]]:
    """Render a continuous-field 2D scene.  Returns (PIL image, diagnostics)."""
    t0 = time.time()
    sc = validate_field_scene(scene)
    W = int(width or sc["width"])
    H = int(height or sc["height"])
    if not (32 <= W <= MAX_SIDE and 32 <= H <= MAX_SIDE):
        raise FieldError(f"width and height must be in [32, {MAX_SIDE}]")
    aa = sc["render"]["aa"]
    if quality:
        q = str(quality).lower()
        if q == "draft":
            aa = 1
        elif q == "standard":
            aa = max(aa, 2)
        elif q == "high":
            aa = 3
        else:
            raise FieldError("quality must be draft, standard or high")
    Hc, Wc = H * aa, W * aa

    xs = (np.arange(Wc, dtype=np.float32) + 0.5) / Wc
    ys = (np.arange(Hc, dtype=np.float32) + 0.5) / Hc
    xx, yy = np.meshgrid(xs, ys)
    # pixel size in normalised units, and the "unit" used for isotropic distances
    px = 1.0 / Wc
    unit = 1.0  # distances are in width-normalised units; y is scaled by aspect where needed

    img = _bg_field(sc["background"], xx, yy).astype(np.float32)
    depth_buf = np.zeros((Hc, Wc), np.float32)
    mats = sc["materials"]

    # ---------------------------------------------------------------- shapes (painter's order by z)
    shapes = sorted(sc["shapes"], key=lambda s: (s.get("z", 0.0), s.get("id", "")))
    field_parts = []
    for s in shapes:
        m = mats[s["material"]]
        typ = s["type"]
        if typ == "noise":
            continue
        bx0, by0, bx1, by1 = _shape_bbox(s)
        soft = float(s.get("soft", 0.0))
        pad = max(0.004, 3.0 * soft)
        iy0 = max(0, int(math.floor((by0 - pad) * Hc))); iy1 = min(Hc, int(math.ceil((by1 + pad) * Hc)) + 1)
        ix0 = max(0, int(math.floor((bx0 - pad) * Wc))); ix1 = min(Wc, int(math.ceil((bx1 + pad) * Wc)) + 1)
        if iy1 <= iy0 or ix1 <= ix0:
            continue
        wxx, wyy = xx[iy0:iy1, ix0:ix1], yy[iy0:iy1, ix0:ix1]
        if typ == "ellipse":
            sd = _sdf_ellipse(wxx, wyy, s["cx"], s["cy"], s["rx"], s["ry"], s["angle"])
        elif typ == "box":
            sd = _sdf_box(wxx, wyy, s["cx"], s["cy"], s["w"], s["h"], s["angle"], s["round"])
        elif typ == "capsule":
            sd = _sdf_capsule(wxx, wyy, s["points"], s["width"], s["closed"])
        elif typ == "polygon":
            sd = _poly_sdf(wxx, wyy, s["points"])
        else:  # plane
            sd = _sdf_box(wxx, wyy, s["cx"], s["cy"], s["w"], s["h"], s["angle"], 0.0)
        if soft > 0:
            sd = sd - soft
        cov = np.clip(0.5 - sd / (px * (1.0 + 2.0 * soft * 40.0)), 0.0, 1.0).astype(np.float32)
        if soft > 0:
            cov = _blur2d(cov, soft * min(Wc, Hc))
        field_parts.append([s, m, (iy0, iy1, ix0, ix1), sd, cov])

    # combined height field for shadows / AO: max over shapes of (height * profile)
    height_dirs = {}
    for li, L in enumerate(sc["lights"]):
        if L["type"] == "directional":
            d = L["direction"]
            n = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2) or 1.0
            height_dirs[li] = (d[0] / n, d[1] / n, d[2] / n)

    # ---------------------------------------------------------------- per-shape shading (windowed)
    base_lights = sc["lights"] or [{"type": "directional", "direction": [-0.4, -0.5, -0.75], "color": [1, 1, 1],
                                    "intensity": 2.5}]
    top_env, bot_env = _env_colors(sc["background"])
    zmap = np.full((Hc, Wc), -1e9, np.float32)
    for s, m, (iy0, iy1, ix0, ix1), sd, cov in field_parts:
        if float(cov.max()) < 0.01:
            continue
        typ = s["type"]
        win = (slice(iy0, iy1), slice(ix0, ix1))
        sub_xx, sub_yy = xx[win], yy[win]
        hmax = float(m["height"])
        bevel = float(m["bevel"])
        lit_lights = base_lights if sc["lights"] else [{"type": "directional", "direction": [-0.4, -0.5, -0.75],
                                                      "color": [1, 1, 1], "intensity": 2.5}]
        prof = np.ones_like(sd)
        Nx = np.zeros_like(sd); Ny = np.zeros_like(sd); Nzz = np.ones_like(sd)
        if typ != "plane":
            size = _shape_size(s)
            bw = max(1e-4, bevel * size)
            t = np.clip(-sd / bw, 0.0, 1.0)
            prof = np.sqrt(np.clip(1.0 - (1.0 - t) ** 2, 0.0, 1.0))
            # exact SDF gradient → slope of the bevel profile: dh/dp = (dh/ds)·∇sd
            if sd.shape[0] > 2 and sd.shape[1] > 2:
                gsd_y, gsd_x = np.gradient(sd, 1.0 / Hc, 1.0 / Wc)
            else:
                e = max(px * 1.5, 1e-4)
                gsd_x = (_eval_sd(s, sub_xx + e, sub_yy) - _eval_sd(s, sub_xx - e, sub_yy)) / (2.0 * e)
                gsd_y = (_eval_sd(s, sub_xx, sub_yy + e) - _eval_sd(s, sub_xx, sub_yy - e)) / (2.0 * e)
            # dh/ds (s = sdf, negative inside): derivative of the rounded profile
            # h = hmax*sqrt(1-(1-t)^2), t=-sd/bw  →  dh/dsd = hmax * (1-t)/(bw*sqrt(1-(1-t)^2))
            den = np.maximum(np.sqrt(np.clip(1.0 - (1.0 - t) ** 2, 1e-6, 1.0)), 1e-4)
            dhds = -hmax * (1.0 - t) / (bw * den)
            dhds = np.where((t > 0.0) & (t < 1.0), dhds, 0.0)
            gx = dhds * gsd_x
            gy = dhds * gsd_y
            # gradient is per normalised unit; convert to a surface slope (height is in the same units)
            Nx = (-gx * 0.9).astype(np.float32)
            Ny = (-gy * 0.9).astype(np.float32)
            Nn = np.sqrt(Nx * Nx + Ny * Ny + 1.0)
            Nx = Nx / Nn; Ny = Ny / Nn; Nzz = 1.0 / Nn
        alb = np.broadcast_to(_s2l(m["albedo"]), sd.shape + (3,)).copy()
        nz = float(m["noise"])
        if nz > 0:
            nval = fbm2(sub_xx * m["noise_scale"], sub_yy * m["noise_scale"] * (W / H), 3, 3.3)
            nval = (nval - 0.5) * 2.0 * nz
            ncol = _s2l(m["noise_color"])
            alb = np.clip(alb + nval[..., None] * ncol[None, None, :] * np.maximum(alb, 0.12), 0.0, 1.0)
        tkind = str(m.get("tex") or "")
        if tkind:
            from zero_image.visual.quilting import texture_for
            try:
                tsz = 256
                tex = texture_for(tkind, tsz, int(m.get("tex_seed", 0)))
                tsc = float(m.get("tex_scale", 3.0))
                tx = np.abs((sub_xx * tsc * tsz).astype(np.int32)) % tsz
                ty = np.abs((sub_yy * tsc * (H / W) * tsz).astype(np.int32)) % tsz
                tlin = _s2l(tex[ty, tx])
                tmean = tlin.mean(axis=(0, 1), keepdims=True) + 1e-3
                tmod = tlin / tmean
                tstr = float(m.get("tex_strength", 0.6))
                alb = np.clip(alb * (1.0 - tstr + tstr * tmod), 0.0, 1.0)
                # bump mapping: the quilted texture's luminance gradient tilts the surface normal
                bump_k = float(m.get("bump", 1.0)) * 8.0
                if bump_k > 0.0:
                    tl = tlin.mean(axis=-1)
                    gy_t, gx_t = np.gradient(tl)
                    Nx = Nx + gx_t * bump_k
                    Ny = Ny + gy_t * bump_k
                    Nn2 = np.sqrt(Nx * Nx + Ny * Ny + 1.0)
                    Nx = Nx / Nn2
                    Ny = Ny / Nn2
                    Nzz = 1.0 / Nn2
            except Exception:
                pass
        rough = float(m["roughness"]); metal = float(m["metallic"]); spec_k = float(m["specular"])
        out = np.zeros(sd.shape + (3,), np.float32)
        for L in lit_lights:
            lc = _s2l(L["color"]) * float(L["intensity"]) * 0.40
            if L["type"] == "ambient":
                out += alb * (_s2l(L["color"]) * float(L["intensity"]))[None, None, :]
                continue
            if L["type"] == "directional":
                d = L["direction"]
                n = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2) or 1.0
                Ldx, Ldy, Ldz = -d[0] / n, -d[1] / n, -d[2] / n
                ndl = np.clip(Nx * Ldx + Ny * Ldy + Nzz * Ldz, 0.0, 1.0)
                atten = 1.0
            else:
                lx = float(L["position"][0]) - sub_xx
                ly = float(L["position"][1]) - sub_yy
                lz = float(L["height"]) - prof * hmax * 0.5
                dist = np.sqrt(lx * lx + ly * ly + lz * lz + 1e-6)
                Ldx, Ldy, Ldz = lx / dist, ly / dist, lz / dist
                ndl = np.clip(Nx * Ldx + Ny * Ldy + Nzz * Ldz, 0.0, 1.0)
                atten = 1.0 / (1.0 + (dist / max(float(L.get("radius", 0.15)), 1e-3)) ** 2 * 3.0)
            sss_k = float(m.get("sss", 0.0))
            sss_extra = None
            if sss_k > 0.0:
                nd_raw = Nx * Ldx + Ny * Ldy + Nzz * Ldz
                wrap = np.clip((nd_raw + sss_k) / (1.0 + sss_k), 0.0, 1.0)
                ndl = np.maximum(ndl, wrap * sss_k * 0.9)
                # warm red-shifted light bleeding through the terminator (skin / wax / marble)
                sss_extra = (wrap * sss_k * 0.45)[..., None] * np.array([1.0, 0.42, 0.28], np.float32)[None, None, :]
            hx, hy, hz = Ldx, Ldy, Ldz + 1.0
            hn = np.sqrt(hx * hx + hy * hy + hz * hz) + 1e-9
            ndh = np.clip(Nx * (hx / hn) + Ny * (hy / hn) + Nzz * (hz / hn), 0.0, 1.0)
            a = max(0.03, rough * rough)
            sp_pow = 2.0 / (a * a) - 2.0
            spec = np.power(ndh, sp_pow) * (sp_pow + 8.0) / (8.0 * math.pi) * spec_k
            spec = np.clip(spec, 0.0, 8.0)
            f0 = 0.04 * (1.0 - metal) + metal * alb
            diff = alb * (1.0 - metal) * (1.0 - 0.04)
            term = diff * ndl[..., None] + f0 * spec[..., None]
            if sss_extra is not None:
                term = term + alb * sss_extra
            if isinstance(atten, float):
                out += term * lc[None, None, :]
            else:
                out += term * (lc[None, None, :] * atten[..., None])
        refl_strength = metal * (1.0 - rough * 0.6) + (1.0 - rough) ** 4 * 0.25
        if float(refl_strength) > 0.01:
            t_env = np.clip(0.5 - Ny * 0.5, 0.0, 1.0)[..., None]
            env = top_env[None, None, :] * t_env + bot_env[None, None, :] * (1.0 - t_env)
            out += env * float(refl_strength) * 0.55 + np.asarray([0.5, 0.55, 0.6], np.float32) * float(refl_strength) * 0.15
        if typ != "plane":
            out *= (0.55 + 0.45 * prof)[..., None]
        if float(m["emission_strength"]) > 0:
            out += _s2l(m["emission"])[None, None, :] * float(m["emission_strength"]) * 0.25
        blur_s = float(m["blur"]) * Wc / 512.0
        d_of = float(sc["post"].get("dof", 0.0))
        if d_of > 0:
            blur_s = max(blur_s, abs(float(m["depth"])) * d_of * Wc * 0.02)
        sub_img = img[win]
        out = np.clip(out, 0.0, 20.0)
        if blur_s > 0.3:
            a_w = (cov * float(s["opacity"]) * float(m["opacity"])).astype(np.float32)
            a_b = _blur2d(a_w, blur_s)
            num = _blur2d(out * a_w[..., None], blur_s)
            src = num / np.maximum(a_b[..., None], 1e-4)
            sub_img[:] = sub_img * (1.0 - a_b[..., None]) + src * a_b[..., None]
            a_final = a_b
        else:
            a_final = (cov * float(s["opacity"]) * float(m["opacity"])).astype(np.float32)
            sub_img[:] = sub_img * (1.0 - a_final[..., None]) + out * a_final[..., None]
        if float(m["depth"]) != 0.0 or typ != "plane":
            db = depth_buf[win]
            depth_buf[win] = np.where(a_final > 0.5, float(m["depth"]) + 0.5, db)
        zm = zmap[win]
        zm[:] = np.where(a_final > 0.5, float(s["z"]), zm)

    # ---------------------------------------------------------------- noise shapes (scene-wide passes)
    for s in sc["shapes"]:
        if s["type"] != "noise":
            continue
        n = fbm2(xx * s["scale"], yy * s["scale"] * (W / H), s["octaves"], s["seed"])
        n = np.clip((n - 0.5) * 2.0 * s["contrast"] * 0.5 + 0.5, 0.0, 1.0)
        delta = (n - 0.5) * 2.0 * s["amount"]
        img = np.clip(img + delta[..., None], 0.0, 20.0)

    # ---------------------------------------------------------------- shadows cast between height shapes
    if sc["render"]["soft_shadows"] and len(field_parts) > 1 and height_dirs:
        hmap = np.zeros((Hc, Wc), np.float32)
        for s_, m_, (jy0, jy1, jx0, jx1), sd_, cov_ in field_parts:
            h = float(m_["height"]) * np.clip(-sd_ / max(1e-3, _shape_size(s_) * float(m_["bevel"])), 0.0, 1.0)
            sub = hmap[jy0:jy1, jx0:jx1]
            sub[:] = np.maximum(sub, np.maximum(h, 0.0) * cov_)
        shadow = np.ones((Hc, Wc), np.float32)
        steps = int(sc["render"]["shadow_steps"])
        best_li, best_int = None, -1.0
        for li, L in enumerate(sc["lights"]):
            if L["type"] == "directional" and height_dirs.get(li, (0, 0, 0))[2] > 1e-3:
                if float(L["intensity"]) > best_int:
                    best_int, best_li = float(L["intensity"]), li
        if best_li is not None:
            dx, dy, dz = height_dirs[best_li]
            occ = np.zeros((Hc, Wc), np.float32)
            for k in range(1, steps + 1):
                t = k * 0.006
                sx = np.clip((xx + dx * t * (W / H)) * Wc, 0, Wc - 1).astype(np.int32)
                sy = np.clip((yy + dy * t) * Hc, 0, Hc - 1).astype(np.int32)
                hh = hmap[sy, sx]
                blocked = hh > hmap + dz * t + 0.002
                occ = np.maximum(occ, blocked.astype(np.float32) * (1.0 - k / (steps + 1.0)) * 0.9)
            shadow = 1.0 - occ
        img = img * (0.35 + 0.65 * shadow)[..., None]

    # ---------------------------------------------------------------- anisotropic fibers (fur / hair / grass)
    fiber_shapes = [fp for fp in field_parts if float(fp[1].get("fiber", 0.0)) > 0.0]
    if fiber_shapes:
        from zero_image.visual.photo import fiber_layer
        rng_f = np.random.default_rng(4242 + int(seed))
        ldx, ldy, best_int = -0.5, -0.5, -1.0
        for L in sc["lights"]:
            if L["type"] == "directional" and float(L["intensity"]) > best_int:
                dd = L["direction"]
                dn = math.sqrt(dd[0] ** 2 + dd[1] ** 2) or 1.0
                ldx, ldy = -dd[0] / dn, -dd[1] / dn
                best_int = float(L["intensity"])
        for s_, m_, (fy0, fy1, fx0, fx1), sd_, cov_ in fiber_shapes:
            wh, ww = fy1 - fy0, fx1 - fx0
            if wh < 4 or ww < 4:
                continue
            sub_x = xx[fy0:fy1, fx0:fx1]
            sub_y = yy[fy0:fy1, fx0:fx1]
            mode = str(m_.get("fiber_flow", "radial")).lower()
            if mode == "down":
                flow = np.zeros((wh, ww, 2), np.float32)
                flow[..., 1] = 1.0
            elif mode == "up":
                flow = np.zeros((wh, ww, 2), np.float32)
                flow[..., 1] = -1.0
            elif mode.startswith("angle"):
                try:
                    a_deg = float(mode.split(":")[1])
                except Exception:
                    a_deg = 0.0
                flow = np.zeros((wh, ww, 2), np.float32)
                flow[..., 0] = math.cos(math.radians(a_deg))
                flow[..., 1] = math.sin(math.radians(a_deg))
            else:  # radial from fiber_origin (normalised) or the shape centre
                org = m_.get("fiber_origin") or [0.5, 0.5]
                ox, oy = float(org[0]), float(org[1])
                if ox == 0.5 and oy == 0.5:
                    bx0, by0, bx1, by1 = _shape_bbox(s_)
                    ox, oy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
                fdx = (sub_x - ox) * (W / H)
                fdy = (sub_y - oy)
                nn = np.sqrt(fdx * fdx + fdy * fdy) + 1e-5
                flow = np.stack([fdx / nn, fdy / nn], axis=-1).astype(np.float32)
            base_lum = img[fy0:fy1, fx0:fx1].mean(axis=-1)
            fd = float(m_.get("fiber", 1.0))
            fl_len = int(m_.get("fiber_length", 14))
            fw = float(m_.get("fiber_width", 1.0))
            ftint = tuple(m_.get("fiber_tint", [1.0, 1.0, 1.0]))
            fsheen = float(m_.get("fiber_sheen", 0.5))
            # multi-scale: long undercoat strands first, then shorter, denser guard hairs on top
            for pass_len, pass_dens, pass_w in ((fl_len, fd * 0.55, fw),
                                                (max(2, int(fl_len * 0.45)), fd * 1.1, max(0.5, fw * 0.8))):
                rgb_f, a_f = fiber_layer(wh, ww, flow, cov_, rng_f, density=pass_dens, length=pass_len,
                                         width=pass_w, tint=ftint, sheen=fsheen, base_lum=base_lum,
                                         light_dir=(ldx, ldy))
                sub_img = img[fy0:fy1, fx0:fx1]
                img[fy0:fy1, fx0:fx1] = sub_img * (1.0 - a_f[..., None]) + rgb_f * a_f[..., None]

    # ---------------------------------------------------------------- fog
    if sc["post"]["fog"] > 0:
        f = float(sc["post"]["fog"])
        fc = _s2l(sc["post"]["fog_color"])
        img = img * (1.0 - f) + fc[None, None, :] * f

    # ---------------------------------------------------------------- post: bloom, tonemap, grade, vignette, grain
    p = sc["post"]
    img = img * float(p["exposure"])
    bl = float(p["bloom"])
    if bl > 0:
        lum = img.max(axis=-1, keepdims=True)
        bright = np.clip((lum - float(p["bloom_threshold"])) / max(1e-3, 1.0 - float(p["bloom_threshold"])), 0.0, 1.0) * img
        img = img + (_blur2d(bright, max(1.2, Wc / 220.0)) * 0.6 + _blur2d(bright, max(3.0, Wc / 70.0)) * 0.4) * bl
    # tone map: ACES filmic (photo signature) when camera pass is on, soft shoulder otherwise
    cam_on = bool(p.get("camera", False))
    if cam_on:
        from zero_image.visual.photo import apply_camera_pass
        # normalised scene depth (0 = nearest shape, 1 = farthest) for the DOF pass
        zvalid = zmap > -1e8
        zdepth = None
        if bool(zvalid.any()):
            zmin = float(zmap[zvalid].min())
            zmax = float(zmap[zvalid].max())
            zdepth = np.where(zvalid, (zmap - zmin) / max(1e-6, zmax - zmin), 0.5).astype(np.float32)
        img = apply_camera_pass(img, cfg=p.get("camera_cfg") or {}, seed=1234 + int(seed), depth=zdepth)
    else:
        img = _tonemap(img)
        # to sRGB
        img = np.where(img <= 0.0031308, img * 12.92, 1.055 * np.power(np.maximum(img, 1e-9), 1.0 / 2.4) - 0.055)
    con = float(p["contrast"])
    if con != 1.0:
        img = np.clip((img - 0.5) * con + 0.5, 0.0, 1.0)
    sat = float(p["saturation"])
    if sat != 1.0:
        lum = (0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2])[..., None]
        img = np.clip(lum + (img - lum) * sat, 0.0, 1.0)
    temp = float(p["temperature"])
    if temp != 0.0:
        img = np.clip(img + np.array([temp, 0.0, -temp], np.float32)[None, None, :] * 0.12, 0.0, 1.0)
    vig = float(p["vignette"])
    if vig > 0:
        yy2, xx2 = np.mgrid[0:Hc, 0:Wc].astype(np.float32)
        nx2 = (xx2 / Wc - 0.5) * 2.0
        ny2 = (yy2 / Hc - 0.5) * 2.0
        dist = np.sqrt(nx2 * nx2 + ny2 * ny2) / math.sqrt(2.0)
        img = img * (1.0 - vig * np.clip((dist - 0.45) / 0.55, 0.0, 1.0) ** 1.6)[..., None]
    gr = float(p["grain"])
    if gr > 0:
        rng = np.random.default_rng(1234 + int(seed))
        img = np.clip(img + rng.normal(0.0, gr, (Hc, Wc, 1)).astype(np.float32), 0.0, 1.0)
    img = np.clip(img, 0.0, 1.0).astype(np.float32)
    pil = Image.fromarray((img * 255.0 + 0.5).astype(np.uint8), mode="RGB")
    if aa > 1:
        pil = pil.resize((W, H), Image.LANCZOS)
    out = np.asarray(pil, np.float32) / 255.0
    lum = 0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]
    gx = np.abs(np.diff(lum, axis=1)).mean(); gy = np.abs(np.diff(lum, axis=0)).mean()
    sat_m = float((out.max(-1) - out.min(-1)).mean())
    rg = out[..., 0] - out[..., 1]; yb = 0.5 * (out[..., 0] + out[..., 1]) - out[..., 2]
    colorful = float(math.sqrt(float(rg.std()) ** 2 + float(yb.std()) ** 2) + 0.3 * math.sqrt(float(rg.mean()) ** 2 + float(yb.mean()) ** 2))
    diag = {"width": W, "height": H, "aa": aa, "shapes": len(sc["shapes"]), "materials": len(sc["materials"]),
            "lights": len(sc["lights"]), "mean_luminance": round(float(lum.mean()), 4),
            "std_luminance": round(float(lum.std()), 4), "mean_saturation": round(sat_m, 4),
            "edge_density": round(float(gx + gy), 4), "colorfulness": round(colorful, 4),
            "clipped_highlights_fraction": round(float((out.max(-1) > 0.995).mean()), 4),
            "render_seconds": round(time.time() - t0, 2), "ascii_preview": _ascii(out)}
    return pil, diag


def _shape_size(s: dict[str, Any]) -> float:
    t = s["type"]
    if t == "ellipse":
        return float(min(s["rx"], s["ry"]))
    if t == "box":
        return float(min(s["w"], s["h"]) * 0.5)
    if t == "capsule":
        return float(s["width"])
    if t == "polygon":
        pts = np.asarray(s["points"], np.float32)
        return float(max(1e-4, min(pts[:, 0].max() - pts[:, 0].min(), pts[:, 1].max() - pts[:, 1].min()) * 0.5))
    return 1.0


def _eval_sd(s: dict[str, Any], xx, yy) -> np.ndarray:
    t = s["type"]
    if t == "ellipse":
        return _sdf_ellipse(xx, yy, s["cx"], s["cy"], s["rx"], s["ry"], s["angle"])
    if t == "box":
        return _sdf_box(xx, yy, s["cx"], s["cy"], s["w"], s["h"], s["angle"], s["round"])
    if t == "capsule":
        return _sdf_capsule(xx, yy, s["points"], s["width"], s["closed"])
    if t == "polygon":
        return _poly_sdf(xx, yy, s["points"])
    return np.full(xx.shape, -1.0, np.float32)


def _ascii(rgb: np.ndarray, cols: int = 72) -> str:
    h, w = rgb.shape[:2]
    rows = max(4, int(cols * (h / w) * 0.5))
    im = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).resize((cols, rows), Image.BILINEAR)
    a = np.asarray(im, np.float32) / 255.0
    lum = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    chars = " .:-=+*#%@"
    return "\n".join("".join(chars[min(9, int(float(lum[y, x]) * 9.99))] for x in range(cols)) for y in range(rows))


def run_field_program(code: str, *, timeout: float = 30.0) -> tuple[dict[str, Any], list[str]]:
    """Execute a sandboxed program that assigns ``scene`` (field scene dict)."""
    from zero_image.visual.program import SceneProgramError, run_program_sandboxed
    try:
        return run_program_sandboxed(code, timeout=timeout, variable="scene")
    except SceneProgramError as exc:
        raise FieldError(str(exc)) from exc
