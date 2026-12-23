"""2D procedural canvas — the LLM's visual instructions become a target raster image.

The connected LLM writes a sandboxed Python program that assigns a ``canvas`` dict describing a
2D painting in normalised coordinates (x: 0→1 left→right, y: 0→1 top→bottom, colours sRGB 0..1):

    canvas = {
      "width": 320, "height": 320,
      "background": {"type": "linear", "p0": [0, 0], "p1": [0, 1],
                     "colors": [[0.05, 0.05, 0.1], [0.9, 0.6, 0.4]]},
      "layers": [
        {"type": "ellipse", "center": [0.5, 0.55], "radii": [0.22, 0.25], "color": [0.8, 0.1, 0.05],
         "feather": 0.05, "opacity": 1.0, "blend": "normal"},
        {"type": "polygon", "points": [[0.1, 0.9], [0.5, 0.7], [0.9, 0.9]], "color": [0.2, 0.3, 0.1]},
        {"type": "line", "points": [[0.2, 0.3], [0.8, 0.4]], "width": 0.02, "color": [1, 1, 1]},
        {"type": "noise", "scale": 6.0, "amount": 0.04, "seed": 1.0},
        {"type": "vignette", "amount": 0.35},
        {"type": "grain", "amount": 0.01, "seed": 3.0},
      ],
    }

No photo and no 3D model is involved: this is the *target* the gradient-descent blob painter will
learn (tens of thousands of Gaussian blobs starting from noise).  Everything is computed in numpy
and Pillow; the program runs in the restricted sandbox (see ``zero_image.visual.program``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from zero_image.visual.mathutil import fbm2, smoothstep
from zero_image.visual.program import SceneProgramError, run_program_sandboxed

MAX_SIDE = 1024
MAX_LAYERS = 400
BLENDS = ("normal", "add", "multiply", "screen")
LAYER_TYPES = ("ellipse", "rect", "polygon", "line", "noise", "vignette", "grain")


class CanvasError(ValueError):
    """Raised when a canvas specification is invalid."""


# --------------------------------------------------------------------------- helpers
def _rgb(c, name: str) -> np.ndarray:
    if not isinstance(c, (list, tuple)) or len(c) != 3:
        raise CanvasError(f"{name} must be [r,g,b]")
    a = np.asarray(c, dtype=np.float32)
    if not np.isfinite(a).all():
        raise CanvasError(f"{name} must be finite")
    if a.max() > 1.5:
        a = a / 255.0
    return np.clip(a, 0.0, 1.0)


def _pair(p, name: str) -> tuple[float, float]:
    if not isinstance(p, (list, tuple)) or len(p) != 2:
        raise CanvasError(f"{name} must be [x,y]")
    return float(p[0]), float(p[1])


def _gradient_stops(colors, n: int, name: str) -> list[np.ndarray]:
    if not isinstance(colors, list) or not (1 <= len(colors) <= 16):
        raise CanvasError(f"{name}.colors must be a list of 1..16 colours")
    return [_rgb(c, f"{name}.colors[{i}]") for i, c in enumerate(colors)]


def _sample_stops(stops: list[np.ndarray], t: np.ndarray) -> np.ndarray:
    """Piecewise-linear colour ramp.  t: array in [0,1] → (...,3)."""
    t = np.clip(t, 0.0, 1.0)
    n = len(stops)
    if n == 1:
        return np.broadcast_to(stops[0], t.shape + (3,)).copy()
    out = np.zeros(t.shape + (3,), dtype=np.float32)
    pos = t * (n - 1)
    i0 = np.minimum(np.floor(pos).astype(np.int32), n - 2)
    f = (pos - i0)[..., None].astype(np.float32)
    for k in range(n - 1):
        m = i0 == k
        if m.any():
            out[m] = stops[k] * (1 - f[m]) + stops[k + 1] * f[m]
    return out


def _grid(W: int, H: int):
    xs = (np.arange(W, dtype=np.float32) + 0.5) / W
    ys = (np.arange(H, dtype=np.float32) + 0.5) / H
    return np.meshgrid(xs, ys)  # xx (H,W), yy (H,W)


def _blend(dst: np.ndarray, color: np.ndarray, alpha: np.ndarray, mode: str) -> np.ndarray:
    """dst (H,W,3), color (3,) or (H,W,3), alpha (H,W)."""
    a = alpha[..., None].astype(np.float32)
    c = color if isinstance(color, np.ndarray) and color.ndim == 3 else np.asarray(color, np.float32)[None, None, :]
    if mode == "normal":
        return dst * (1 - a) + c * a
    if mode == "add":
        return dst + c * a
    if mode == "multiply":
        return dst * (1 - a + c * a)
    if mode == "screen":
        return 1.0 - (1.0 - dst) * (1.0 - c * a)
    raise CanvasError(f"unknown blend mode {mode!r}; use one of {BLENDS}")


def _background(spec: Any, W: int, H: int) -> np.ndarray:
    xx, yy = _grid(W, H)
    if spec is None:
        return np.zeros((H, W, 3), np.float32)
    if not isinstance(spec, dict):
        raise CanvasError("background must be an object")
    typ = str(spec.get("type", "solid")).lower()
    if typ == "solid":
        return np.broadcast_to(_rgb(spec.get("color", [0, 0, 0]), "background.color"), (H, W, 3)).copy()
    if typ == "linear":
        stops = _gradient_stops(spec.get("colors", [[0, 0, 0], [1, 1, 1]]), 2, "background")
        x0, y0 = _pair(spec.get("p0", [0, 0]), "background.p0")
        x1, y1 = _pair(spec.get("p1", [1, 1]), "background.p1")
        dx, dy = x1 - x0, y1 - y0
        den = dx * dx + dy * dy
        if den < 1e-12:
            return np.broadcast_to(stops[0], (H, W, 3)).copy()
        t = ((xx - x0) * dx + (yy - y0) * dy) / den
        return _sample_stops(stops, t).astype(np.float32)
    if typ == "radial":
        stops = _gradient_stops(spec.get("colors", [[1, 1, 1], [0, 0, 0]]), 2, "background")
        cx, cy = _pair(spec.get("center", [0.5, 0.5]), "background.center")
        rx, ry = _pair(spec.get("radii", [0.7, 0.7]), "background.radii")
        d = np.sqrt(((xx - cx) / max(rx, 1e-6)) ** 2 + ((yy - cy) / max(ry, 1e-6)) ** 2)
        return _sample_stops(stops, d).astype(np.float32)
    raise CanvasError(f"unknown background type {typ!r} (solid, linear, radial)")


def _soft_mask(d: np.ndarray, feather: float) -> np.ndarray:
    """Coverage from a signed distance-like field d (inside where d<=1); feather in same units."""
    if feather <= 1e-6:
        return (d <= 1.0).astype(np.float32)
    return (1.0 - smoothstep(1.0 - feather, 1.0 + feather, d)).astype(np.float32)


def _poly_mask(points: list[Any], W: int, H: int, feather: float) -> np.ndarray:
    ss = 2
    im = Image.new("L", (W * ss, H * ss), 0)
    pts = []
    for i, p in enumerate(points):
        x, y = _pair(p, f"points[{i}]")
        pts.append((x * W * ss, y * H * ss))
    if len(pts) < 3:
        raise CanvasError("polygon needs at least 3 points")
    ImageDraw.Draw(im).polygon(pts, fill=255)
    im = im.resize((W, H), Image.LANCZOS)
    if feather > 1e-4:
        im = im.filter(ImageFilter.GaussianBlur(radius=max(0.5, feather * min(W, H))))
    return (np.asarray(im, dtype=np.float32) / 255.0)


def _stroke_mask(points: list[Any], W: int, H: int, width: float, feather: float, closed: bool = False) -> np.ndarray:
    ss = 2
    im = Image.new("L", (W * ss, H * ss), 0)
    d = ImageDraw.Draw(im)
    pts = []
    for i, p in enumerate(points):
        x, y = _pair(p, f"points[{i}]")
        pts.append((x * W * ss, y * H * ss))
    if len(pts) < 2:
        raise CanvasError("line needs at least 2 points")
    if closed:
        pts = pts + [pts[0]]
    wpx = max(1, int(round(width * min(W, H) * ss)))
    d.line(pts, fill=255, width=wpx, joint="curve")
    r = wpx / 2.0
    for (x, y) in pts:
        d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    im = im.resize((W, H), Image.LANCZOS)
    if feather > 1e-4:
        im = im.filter(ImageFilter.GaussianBlur(radius=max(0.5, feather * min(W, H))))
    return (np.asarray(im, dtype=np.float32) / 255.0)


def _apply_layer(img: np.ndarray, layer: dict[str, Any], W: int, H: int, xx, yy) -> np.ndarray:
    typ = str(layer.get("type", "")).lower()
    op = float(layer.get("opacity", 1.0))
    op = max(0.0, min(1.0, op))
    feather = float(layer.get("feather", 0.0))
    blend = str(layer.get("blend", "normal")).lower()

    if typ == "ellipse":
        cx, cy = _pair(layer.get("center", [0.5, 0.5]), "ellipse.center")
        rx, ry = _pair(layer.get("radii", [0.2, 0.2]), "ellipse.radii")
        rot = math.radians(float(layer.get("rotation", 0.0)))
        c, s = math.cos(rot), math.sin(rot)
        dx, dy = xx - cx, yy - cy
        u = (dx * c + dy * s) / max(rx, 1e-6)
        v = (-dx * s + dy * c) / max(ry, 1e-6)
        cov = _soft_mask(np.sqrt(u * u + v * v), feather)
        return _blend(img, _rgb(layer.get("color", [1, 1, 1]), "ellipse.color"), cov * op, blend)

    if typ == "rect":
        cx, cy = _pair(layer.get("center", [0.5, 0.5]), "rect.center")
        sw, sh = _pair(layer.get("size", [0.2, 0.2]), "rect.size")
        rot = math.radians(float(layer.get("rotation", 0.0)))
        c, s = math.cos(rot), math.sin(rot)
        dx, dy = xx - cx, yy - cy
        u = np.abs(dx * c + dy * s) / max(sw / 2.0, 1e-6)
        v = np.abs(-dx * s + dy * c) / max(sh / 2.0, 1e-6)
        cov = _soft_mask(np.maximum(u, v), feather)
        return _blend(img, _rgb(layer.get("color", [1, 1, 1]), "rect.color"), cov * op, blend)

    if typ == "polygon":
        cov = _poly_mask(layer.get("points", []), W, H, feather)
        return _blend(img, _rgb(layer.get("color", [1, 1, 1]), "polygon.color"), cov * op, blend)

    if typ == "line":
        cov = _stroke_mask(layer.get("points", []), W, H, float(layer.get("width", 0.01)), feather,
                           bool(layer.get("closed", False)))
        return _blend(img, _rgb(layer.get("color", [1, 1, 1]), "line.color"), cov * op, blend)

    if typ == "noise":
        scale = float(layer.get("scale", 6.0))
        amount = float(layer.get("amount", 0.05))
        seed = float(layer.get("seed", 1.0))
        n = fbm2(xx * scale * 4.0, yy * scale * 4.0, int(layer.get("octaves", 4)), seed)
        delta = (n - 0.5) * 2.0 * amount
        if "color" in layer:
            c = _rgb(layer["color"], "noise.color")
            return np.clip(img + delta[..., None] * c[None, None, :] * op, 0, 1)
        return np.clip(img + delta[..., None] * op, 0, 1)

    if typ == "vignette":
        amount = float(layer.get("amount", 0.3))
        inner = float(layer.get("inner", 0.45))
        outer = float(layer.get("outer", 1.0))
        d = np.sqrt(((xx - 0.5) * 2) ** 2 + ((yy - 0.5) * 2) ** 2) / math.sqrt(2.0)
        v = 1.0 - amount * smoothstep(inner, outer, d)
        return img * v[..., None]

    if typ == "grain":
        amount = float(layer.get("amount", 0.01))
        seed = int(layer.get("seed", 0))
        rng = np.random.default_rng(seed)
        return np.clip(img + rng.normal(0.0, amount, (H, W, 1)).astype(np.float32), 0, 1)

    raise CanvasError(f"unknown layer type {typ!r} (ellipse, rect, polygon, line, noise, vignette, grain)")


def validate_canvas(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise CanvasError("canvas must be a dict")
    W = int(data.get("width", 320))
    H = int(data.get("height", 320))
    if not (32 <= W <= MAX_SIDE and 32 <= H <= MAX_SIDE):
        raise CanvasError(f"canvas size must be in [32,{MAX_SIDE}]")
    layers = data.get("layers") or []
    if not isinstance(layers, list) or len(layers) > MAX_LAYERS:
        raise CanvasError(f"layers must be a list of at most {MAX_LAYERS} items")
    for i, layer in enumerate(layers):
        if not isinstance(layer, dict):
            raise CanvasError(f"layer {i} must be an object")
        typ = str(layer.get("type", "")).lower()
        if typ not in LAYER_TYPES:
            raise CanvasError(f"layer {i}: unknown type {typ!r} (use one of {', '.join(LAYER_TYPES)})")
    return {"name": str(data.get("name", "canvas"))[:120], "width": W, "height": H,
            "background": data.get("background"), "layers": layers}


def render_canvas(canvas: dict[str, Any]) -> tuple[Image.Image, dict[str, Any]]:
    """Rasterise a validated canvas dict into an sRGB image + diagnostics."""
    c = validate_canvas(canvas)
    W, H = c["width"], c["height"]
    xx, yy = _grid(W, H)
    img = _background(c["background"], W, H)
    for i, layer in enumerate(c["layers"]):
        if not isinstance(layer, dict):
            raise CanvasError(f"layer {i} must be an object")
        try:
            img = _apply_layer(img, layer, W, H, xx, yy)
        except CanvasError as exc:
            raise CanvasError(f"layer {i} ({layer.get('type')}): {exc}") from exc
    img = np.clip(img, 0.0, 1.0).astype(np.float32)
    lum = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    diag = {"width": W, "height": H, "layers": len(c["layers"]),
            "mean_luminance": round(float(lum.mean()), 4), "std_luminance": round(float(lum.std()), 4),
            "mean_saturation": round(float((img.max(-1) - img.min(-1)).mean()), 4)}
    pil = Image.fromarray((img * 255.0 + 0.5).astype(np.uint8), mode="RGB")
    return pil, diag


def execute_canvas_program(code: str, timeout: float = 10.0) -> tuple[dict[str, Any], list[str]]:
    """Run a sandboxed LLM canvas program (must assign ``canvas``)."""
    try:
        return run_program_sandboxed(code, timeout=timeout, variable="canvas")
    except SceneProgramError as exc:
        raise CanvasError(str(exc)) from exc
