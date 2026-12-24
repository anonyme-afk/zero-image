"""Procedural paint programs — the LLM's visual reasoning becomes an original raster image.

The connected LLM writes a short *paint program* in the restricted sandbox.  The program calls a
flat drawing API (``fill``, ``ellipse``, ``polygon``, ``line``, ``dots``, ``blob``, ``text``,
``noise``, ``blur``, ``layer_begin`` / ``layer_end`` ...) that records a display list; this module
rasterises that display list with NumPy + Pillow + OpenCV into a real PNG.  No photograph, no
reference image, no external image-generation API and no pretrained model is involved.

Coordinates are normalised: x in [0, 1] left→right, y in [0, 1] top→bottom.  Radii are fractions
of the canvas width (x) and height (y); stroke widths and softness are fractions of min(W, H).
Angles are degrees, clockwise on screen.  Colours are sRGB floats in [0, 1].

Example paint program::

    fill("linear", stops=[[0.0, [0.04, 0.06, 0.16]], [0.55, [0.55, 0.25, 0.25]], [1.0, [0.99, 0.62, 0.25]]])
    glow(0.5, 0.55, 0.22, [1.0, 0.75, 0.35], strength=0.55)
    # sun
    ellipse(0.5, 0.56, 0.07, 0.07 * 512 / 768, [1.0, 0.9, 0.6], soft=0.004)
    # dark ridge
    polygon(smooth([[0.0, 0.72], [0.2, 0.62], [0.45, 0.7], [0.7, 0.6], [1.0, 0.68], [1.0, 1.0], [0.0, 1.0]], 8),
            [0.06, 0.05, 0.1])
    layer_begin(opacity=0.6, blur=0.01, blend="screen")
    line(bez([0.1, 0.8], [0.35, 0.5], [0.6, 0.95], [0.9, 0.7]), 0.01, [1.0, 0.5, 0.2])
    layer_end()
    vignette(0.35)
    grain(0.012, seed=3)
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from zero_image.paint.library import PAINT_LIBRARY
from zero_image.visual.program import SceneProgramError, run_program_sandboxed

try:  # OpenCV is an existing dependency of the project; fall back to Pillow if missing
    import cv2  # type: ignore
except Exception:  # noqa: BLE001
    cv2 = None  # type: ignore

MAX_SIDE = 1024
MAX_OPS = 4000
MAX_DEPTH = 6
QUALITY_SS = {"draft": 1, "standard": 2, "high": 3}
BLENDS = ("normal", "add", "multiply", "screen", "overlay", "soft-light")

# ----------------------------------------------------------------------------------------------- prelude
PAINT_PRELUDE = r'''
OPS = []
STACK = [OPS]
LAYERS = []

def _add(op):
    STACK[-1].append(op)

def _c3(c):
    if c is None:
        return None
    return [float(c[0]), float(c[1]), float(c[2])]

def _stops(st):
    if st is None:
        return None
    out = []
    for s in st:
        out.append([float(s[0]), _c3(s[1])])
    return out

def _grad(g):
    if g is None:
        return None
    out = {"stops": _stops(g.get("stops"))}
    for k in g:
        if k != "stops":
            v = g[k]
            if isinstance(v, (list, tuple)):
                out[k] = [float(v[0]), float(v[1])]
            else:
                out[k] = float(v)
    return out

def fill(kind="solid", color=None, stops=None, p0=None, p1=None, center=None, radius=None,
         angle=0.0, opacity=1.0, blend="normal"):
    _add({"op": "fill", "kind": kind, "color": _c3(color), "stops": _stops(stops), "p0": p0, "p1": p1,
          "center": center, "radius": radius, "angle": float(angle), "opacity": float(opacity), "blend": blend})

def ellipse(cx, cy, rx, ry, color=None, angle=0.0, soft=0.0, opacity=1.0, blend="normal", grad=None):
    _add({"op": "ellipse", "cx": float(cx), "cy": float(cy), "rx": float(rx), "ry": float(ry),
          "color": _c3(color), "angle": float(angle), "soft": float(soft), "opacity": float(opacity),
          "blend": blend, "grad": _grad(grad)})

def rect(cx, cy, w, h, color=None, angle=0.0, radius=0.0, soft=0.0, opacity=1.0, blend="normal", grad=None):
    _add({"op": "rect", "cx": float(cx), "cy": float(cy), "w": float(w), "h": float(h), "color": _c3(color),
          "angle": float(angle), "radius": float(radius), "soft": float(soft), "opacity": float(opacity),
          "blend": blend, "grad": _grad(grad)})

def polygon(points, color=None, soft=0.0, opacity=1.0, blend="normal", grad=None):
    pts = []
    for p in points:
        pts.append([float(p[0]), float(p[1])])
    _add({"op": "polygon", "points": pts, "color": _c3(color), "soft": float(soft),
          "opacity": float(opacity), "blend": blend, "grad": _grad(grad)})

def line(points, width, color, closed=False, soft=0.0, opacity=1.0, blend="normal"):
    pts = []
    for p in points:
        pts.append([float(p[0]), float(p[1])])
    _add({"op": "line", "points": pts, "width": float(width), "color": _c3(color), "closed": bool(closed),
          "soft": float(soft), "opacity": float(opacity), "blend": blend})

def dots(pts, color=None, opacity=1.0, blend="normal", soft=0.0):
    out = []
    for p in pts:
        out.append([float(p[0]), float(p[1]), float(p[2])])
    cols = None
    if color is not None:
        if len(color) == 3 and not isinstance(color[0], (list, tuple)):
            cols = [_c3(color)]
        else:
            cols = []
            for c in color:
                cols.append(_c3(c))
    _add({"op": "dots", "pts": out, "colors": cols, "opacity": float(opacity), "blend": blend, "soft": float(soft)})

def blob(cx, cy, rx, ry, color, strength=0.5, power=2.0, mode="normal", angle=0.0):
    _add({"op": "blob", "cx": float(cx), "cy": float(cy), "rx": float(rx), "ry": float(ry),
          "color": _c3(color), "strength": float(strength), "power": float(power), "mode": mode, "angle": float(angle)})

def glow(cx, cy, radius, color, strength=0.3, power=2.0):
    _add({"op": "glow", "cx": float(cx), "cy": float(cy), "radius": float(radius), "color": _c3(color),
          "strength": float(strength), "power": float(power)})

def text(text, x, y, size, color, angle=0.0, anchor="mm", font="sans", opacity=1.0, blend="normal", bold=False):
    _add({"op": "text", "text": str(text), "x": float(x), "y": float(y), "size": float(size), "color": _c3(color),
          "angle": float(angle), "anchor": anchor, "font": font, "opacity": float(opacity), "blend": blend,
          "bold": bool(bold)})

def noise(scale=4.0, octaves=4, amount=0.05, seed=0.0, mode="add", color=None, contrast=1.0):
    _add({"op": "noise", "scale": float(scale), "octaves": int(octaves), "amount": float(amount),
          "seed": float(seed), "mode": mode, "color": _c3(color), "contrast": float(contrast)})

def grain(amount=0.01, seed=0):
    _add({"op": "grain", "amount": float(amount), "seed": float(seed)})

def vignette(amount=0.3, inner=0.45, outer=1.0):
    _add({"op": "vignette", "amount": float(amount), "inner": float(inner), "outer": float(outer)})

def grade(exposure=0.0, contrast=1.0, saturation=1.0, temperature=0.0):
    _add({"op": "grade", "exposure": float(exposure), "contrast": float(contrast), "saturation": float(saturation),
          "temperature": float(temperature)})

def blur(sigma=2.0):
    _add({"op": "blur", "sigma": float(sigma)})

def mask_ellipse(cx, cy, rx, ry, angle=0.0, soft=0.0):
    return {"shape": "ellipse", "cx": float(cx), "cy": float(cy), "rx": float(rx), "ry": float(ry),
            "angle": float(angle), "soft": float(soft)}

def mask_rect(cx, cy, w, h, angle=0.0, radius=0.0, soft=0.0):
    return {"shape": "rect", "cx": float(cx), "cy": float(cy), "w": float(w), "h": float(h),
            "angle": float(angle), "radius": float(radius), "soft": float(soft)}

def mask_polygon(points, soft=0.0):
    pts = []
    for p in points:
        pts.append([float(p[0]), float(p[1])])
    return {"shape": "polygon", "points": pts, "soft": float(soft)}

def layer_begin(opacity=1.0, blur=0.0, blend="normal", mask=None, base="transparent"):
    L = {"opacity": float(opacity), "blur": float(blur), "blend": blend, "mask": mask, "base": base, "ops": []}
    LAYERS.append(L)
    STACK.append(L["ops"])

def layer_end():
    L = LAYERS.pop()
    STACK.pop()
    _add({"op": "layer", "ops": L["ops"], "opacity": L["opacity"], "blur": L["blur"], "blend": L["blend"],
          "mask": L["mask"], "base": L["base"]})

# ---------------------------------------------------------------------------------- geometry helpers
def lerp(a, b, t):
    return a + (b - a) * t

def mix(c1, c2, t):
    return [c1[0] + (c2[0] - c1[0]) * t, c1[1] + (c2[1] - c1[1]) * t, c1[2] + (c2[2] - c1[2]) * t]

def hsv(h, s, v):
    h = (h % 360.0) / 60.0
    c = v * s
    x = c * (1.0 - abs(h % 2.0 - 1.0))
    m = v - c
    if h < 1.0:
        r, g, b = c, x, 0.0
    elif h < 2.0:
        r, g, b = x, c, 0.0
    elif h < 3.0:
        r, g, b = 0.0, c, x
    elif h < 4.0:
        r, g, b = 0.0, x, c
    elif h < 5.0:
        r, g, b = x, 0.0, c
    else:
        r, g, b = c, 0.0, x
    return [r + m, g + m, b + m]

def rng(seed=1):
    st = [float(seed) * 1.0 + 0.12345]
    def nxt():
        st[0] = (st[0] * 1664525.0 + 1013904223.0) % 4294967296.0
        return st[0] / 4294967296.0
    return nxt

def rot(p, cx, cy, deg):
    a = deg * math.pi / 180.0
    c = math.cos(a)
    s = math.sin(a)
    dx = p[0] - cx
    dy = p[1] - cy
    return [cx + dx * c - dy * s, cy + dx * s + dy * c]

def bez(p0, p1, p2, p3, n=16):
    out = []
    for k in range(n + 1):
        t = k / n
        u = 1.0 - t
        b0 = u * u * u
        b1 = 3.0 * u * u * t
        b2 = 3.0 * u * t * t
        b3 = t * t * t
        out.append([b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0],
                    b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1]])
    return out

def smooth(points, n=8, closed=False):
    pts = points
    m = len(pts)
    if m < 2:
        return pts
    out = []
    segs = m if closed else m - 1
    for i in range(segs):
        p1 = pts[i % m]
        p2 = pts[(i + 1) % m]
        if closed or i > 0:
            p0 = pts[(i - 1) % m]
        else:
            p0 = p1
        if closed or i + 2 < m:
            p3 = pts[(i + 2) % m]
        else:
            p3 = p2
        for k in range(n):
            t = k / n
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (2.0 * p1[0] + (-p0[0] + p2[0]) * t + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                       + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3)
            y = 0.5 * (2.0 * p1[1] + (-p0[1] + p2[1]) * t + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                       + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3)
            out.append([x, y])
    out.append(pts[0] if closed else pts[-1])
    return out

def arc(cx, cy, rx, ry, a0, a1, n=24):
    out = []
    for k in range(n + 1):
        a = (a0 + (a1 - a0) * k / n) * math.pi / 180.0
        out.append([cx + rx * math.cos(a), cy + ry * math.sin(a)])
    return out

def star(cx, cy, r_out, r_in, n=5, angle=-90.0):
    out = []
    for k in range(2 * n):
        a = (angle + 180.0 * k / n) * math.pi / 180.0
        r = r_out if k % 2 == 0 else r_in
        out.append([cx + r * math.cos(a), cy + r * math.sin(a)])
    return out
'''


class PaintError(ValueError):
    """Raised when a paint specification or program is invalid."""


# ----------------------------------------------------------------------------------------------- colours
def _rgb(c: Any, name: str = "color") -> np.ndarray:
    if c is None:
        raise PaintError(f"{name} is required")
    if not isinstance(c, (list, tuple)) or len(c) != 3:
        raise PaintError(f"{name} must be [r,g,b]")
    a = np.asarray(c, dtype=np.float32)
    if not np.isfinite(a).all():
        raise PaintError(f"{name} must be finite")
    if a.max() > 1.5:
        a = a / 255.0
    return np.clip(a, 0.0, 1.0)


def _sample_stops(stops: list[Any], t: np.ndarray) -> np.ndarray:
    """Piecewise-linear colour ramp.  t: (H,W) → (H,W,3)."""
    cols = []
    pos = []
    for s in stops:
        pos.append(float(s[0]))
        cols.append(_rgb(s[1], "stops colour"))
    t = np.clip(t, 0.0, 1.0)
    out = np.zeros(t.shape + (3,), np.float32)
    for k in range(len(cols)):
        if k == 0:
            w = np.clip((pos[1] - t) / max(pos[1] - pos[0], 1e-6), 0.0, 1.0) if len(cols) > 1 else np.ones_like(t)
            out += cols[0][None, None, :] * w[..., None]
        elif k == len(cols) - 1:
            w = np.clip((t - pos[k - 1]) / max(pos[k] - pos[k - 1], 1e-6), 0.0, 1.0) if len(cols) > 1 else np.ones_like(t)
            out += cols[k][None, None, :] * w[..., None]
        else:
            w0 = np.clip((t - pos[k - 1]) / max(pos[k] - pos[k - 1], 1e-6), 0.0, 1.0)
            w1 = np.clip((pos[k + 1] - t) / max(pos[k + 1] - pos[k], 1e-6), 0.0, 1.0)
            w = np.minimum(w0, w1)
            out += cols[k][None, None, :] * w[..., None]
    # when t is outside the stop range the outer colours are held
    if len(cols) > 1:
        lo = np.clip(t / max(pos[0], 1e-6), 0.0, 1.0) if pos[0] > 0 else np.ones_like(t)
        hi = np.clip((1.0 - t) / max(1.0 - pos[-1], 1e-6), 0.0, 1.0) if pos[-1] < 1 else np.ones_like(t)
        out += cols[0][None, None, :] * (lo * (t < pos[0]))[..., None]
        out += cols[-1][None, None, :] * (hi * (t > pos[-1]))[..., None]
    return np.clip(out, 0.0, 1.0)


# ----------------------------------------------------------------------------------------------- context
class _Ctx:
    """Render context: pixel grids and the internal (supersampled) resolution."""

    def __init__(self, width: int, height: int, ss: int):
        self.W = int(width)
        self.H = int(height)
        self.ss = int(ss)
        self.Ws = self.W * self.ss
        self.Hs = self.H * self.ss
        self.xx = (np.arange(self.Ws, dtype=np.float32)[None, :] + 0.5) / self.Ws
        self.yy = (np.arange(self.Hs, dtype=np.float32)[:, None] + 0.5) / self.Hs
        self.pxx = self.xx * self.Ws
        self.pyy = self.yy * self.Hs
        self.min_side = float(min(self.Ws, self.Hs))

    def grid(self):
        return np.broadcast_to(self.xx, (self.Hs, self.Ws)), np.broadcast_to(self.yy, (self.Hs, self.Ws))

    def grad_field(self, g: dict[str, Any]) -> np.ndarray:
        """Evaluate a gradient spec into a (Hs, Ws, 3) colour field."""
        stops = g.get("stops")
        if not stops:
            raise PaintError("gradient needs stops")
        xx, yy = self.grid()
        if g.get("p0") is not None and g.get("p1") is not None:
            x0, y0 = float(g["p0"][0]), float(g["p0"][1])
            x1, y1 = float(g["p1"][0]), float(g["p1"][1])
            dx, dy = x1 - x0, y1 - y0
            den = dx * dx + dy * dy
            t = ((xx - x0) * dx + (yy - y0) * dy) / max(den, 1e-9)
        elif g.get("center") is not None:
            cx, cy = float(g["center"][0]), float(g["center"][1])
            rad = g.get("radius", 0.5)
            if isinstance(rad, (list, tuple)):
                rx, ry = max(float(rad[0]), 1e-6), max(float(rad[1]), 1e-6)
            else:
                rx = ry = max(float(rad), 1e-6)
            t = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
        else:
            t = yy
        return _sample_stops(stops, t)


# ----------------------------------------------------------------------------------------------- blur
def _blur_arr(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of a float32 (H,W) or (H,W,C) array by ``sigma`` pixels."""
    if sigma <= 0.05:
        return arr
    if cv2 is not None:
        return cv2.GaussianBlur(arr, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma),
                                borderType=cv2.BORDER_REPLICATE)
    # Pillow fallback (per channel)
    a = np.clip(arr, 0.0, 1.0) if arr.max() <= 1.5 else arr
    if a.ndim == 2:
        im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8), mode="L")
        im = im.filter(ImageFilter.GaussianBlur(radius=float(sigma)))
        return np.asarray(im, np.float32) / 255.0
    chans = []
    for c in range(a.shape[-1]):
        chans.append(_blur_arr(a[..., c], sigma))
    return np.stack(chans, axis=-1)


# ----------------------------------------------------------------------------------------------- masks
def _mask_shape(spec: Any, ctx: _Ctx) -> np.ndarray:
    """Coverage (Hs,Ws) float32 in [0,1] for a mask dict or a shape op."""
    if spec is None:
        return np.ones((ctx.Hs, ctx.Ws), np.float32)
    if not isinstance(spec, dict):
        raise PaintError("mask must be an object")
    shape = str(spec.get("shape") or spec.get("op") or "")
    soft = float(spec.get("soft", 0.0))
    if shape == "ellipse":
        m = _ellipse_cov(ctx, spec["cx"], spec["cy"], spec["rx"], spec["ry"], float(spec.get("angle", 0.0)))
    elif shape == "rect":
        m = _rect_cov(ctx, spec["cx"], spec["cy"], spec["w"], spec["h"], float(spec.get("angle", 0.0)),
                      float(spec.get("radius", 0.0)))
    elif shape == "polygon":
        m = _polygon_cov(ctx, spec["points"])
    else:
        raise PaintError(f"unknown mask shape {shape!r} (ellipse, rect, polygon)")
    if soft > 0:
        m = _blur_arr(m, soft * ctx.min_side)
    return np.clip(m, 0.0, 1.0).astype(np.float32)


def _ellipse_cov(ctx: _Ctx, cx, cy, rx, ry, angle=0.0) -> np.ndarray:
    dx = ctx.pxx - cx * ctx.Ws
    dy = ctx.pyy - cy * ctx.Hs
    if abs(angle) > 1e-6:
        a = math.radians(angle)
        c, s = math.cos(a), math.sin(a)
        u = dx * c + dy * s
        v = -dx * s + dy * c
    else:
        u, v = dx, dy
    rx_p = max(rx * ctx.Ws, 1e-6)
    ry_p = max(ry * ctx.Hs, 1e-6)
    q = np.sqrt((u / rx_p) ** 2 + (v / ry_p) ** 2)
    d = (q - 1.0) * min(rx_p, ry_p)  # approx. signed distance in pixels
    return np.clip(0.5 - d, 0.0, 1.0).astype(np.float32)


def _rect_cov(ctx: _Ctx, cx, cy, w, h, angle=0.0, radius=0.0) -> np.ndarray:
    dx = ctx.pxx - cx * ctx.Ws
    dy = ctx.pyy - cy * ctx.Hs
    if abs(angle) > 1e-6:
        a = math.radians(angle)
        c, s = math.cos(a), math.sin(a)
        u = dx * c + dy * s
        v = -dx * s + dy * c
    else:
        u, v = dx, dy
    hw = max(w * ctx.Ws * 0.5, 1e-6)
    hh = max(h * ctx.Hs * 0.5, 1e-6)
    rad = float(np.clip(radius * ctx.min_side, 0.0, min(hw, hh)))
    qx = np.abs(u) - hw + rad
    qy = np.abs(v) - hh + rad
    d = np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2) + np.minimum(np.maximum(qx, qy), 0.0) - rad
    return np.clip(0.5 - d, 0.0, 1.0).astype(np.float32)


def _polygon_mask_pil(ctx: _Ctx, points) -> np.ndarray:
    if len(points) < 3:
        raise PaintError("polygon needs at least 3 points")
    im = Image.new("L", (ctx.Ws, ctx.Hs), 0)
    pts = [(float(p[0]) * ctx.Ws, float(p[1]) * ctx.Hs) for p in points]
    ImageDraw.Draw(im).polygon(pts, fill=255)
    return np.asarray(im, np.float32) / 255.0


def _polygon_cov(ctx: _Ctx, points) -> np.ndarray:
    return _polygon_mask_pil(ctx, points)


def _line_mask_pil(ctx: _Ctx, points, width_px: float, closed: bool) -> np.ndarray:
    if len(points) < 2:
        raise PaintError("line needs at least 2 points")
    im = Image.new("L", (ctx.Ws, ctx.Hs), 0)
    d = ImageDraw.Draw(im)
    pts = [(float(p[0]) * ctx.Ws, float(p[1]) * ctx.Hs) for p in points]
    if closed:
        pts = pts + [pts[0]]
    w = max(1, int(round(width_px)))
    d.line(pts, fill=255, width=w, joint="curve")
    r = w / 2.0
    for (x, y) in pts:
        d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    return np.asarray(im, np.float32) / 255.0


# ----------------------------------------------------------------------------------------------- compositing
def _blend_pixelwise(dst: np.ndarray, color: np.ndarray, cov: np.ndarray, mode: str) -> np.ndarray:
    """dst (H,W,3), color (3,) or (H,W,3), cov (H,W), mode in BLENDS.  Returns new array."""
    a = cov[..., None]
    c = color if (isinstance(color, np.ndarray) and color.ndim == 3) else np.asarray(color, np.float32)[None, None, :]
    if mode == "normal":
        return dst * (1.0 - a) + c * a
    if mode == "add":
        return dst + c * a
    if mode == "multiply":
        return dst * (1.0 - a + c * a)
    if mode == "screen":
        return 1.0 - (1.0 - dst) * (1.0 - np.clip(c * a, 0.0, 1.0))
    if mode == "overlay":
        lo = 2.0 * dst * c
        hi = 1.0 - 2.0 * (1.0 - dst) * (1.0 - c)
        blended = np.where(dst < 0.5, lo, hi)
        return dst * (1.0 - a) + blended * a
    if mode == "soft-light":
        blended = (1.0 - 2.0 * c) * dst * dst + 2.0 * c * dst
        return dst * (1.0 - a) + blended * a
    raise PaintError(f"unknown blend mode {mode!r}; use one of {BLENDS}")


# ----------------------------------------------------------------------------------------------- op application
def _apply_op(canvas: np.ndarray, op: dict[str, Any], ctx: _Ctx, alpha: np.ndarray | None = None):
    """Apply one op.  Returns (canvas, alpha).  ``alpha`` is None for an opaque canvas, or a
    (Hs,Ws) coverage array when drawing into a transparent layer."""
    typ = str(op.get("op", "")).lower()
    opacity = float(np.clip(op.get("opacity", 1.0), 0.0, 1.0))
    blend = str(op.get("blend", "normal")).lower()
    if blend not in BLENDS:
        raise PaintError(f"unknown blend mode {blend!r}")

    def put(color, cov, mode=blend, op_=opacity):
        nonlocal canvas, alpha
        # only touch the bounding box of non-zero coverage: full-canvas float ops on every tiny
        # ellipse were the main cost (16 s for a 20-op scene before this optimisation)
        ys = np.flatnonzero(cov.max(axis=1) > 1e-4)
        if ys.size == 0:
            return
        xs = np.flatnonzero(cov.max(axis=0) > 1e-4)
        y0, y1 = int(ys[0]), int(ys[-1]) + 1
        x0, x1 = int(xs[0]), int(xs[-1]) + 1
        sub = cov[y0:y1, x0:x1] * np.float32(op_)
        np.clip(sub, 0.0, 1.0, out=sub)
        dst = canvas[y0:y1, x0:x1]
        col = color if (isinstance(color, np.ndarray) and color.ndim == 3) else None
        if col is not None:
            col = col[y0:y1, x0:x1]
        if alpha is None:
            canvas[y0:y1, x0:x1] = _blend_pixelwise(dst, col if col is not None else color, sub, mode)
        else:
            a_sub = alpha[y0:y1, x0:x1]
            if mode == "normal":
                keep = a_sub * (1.0 - sub)
                na = keep + sub
                src = col if col is not None else np.asarray(color, np.float32)
                canvas[y0:y1, x0:x1] = (dst * keep[..., None] + src * sub[..., None]) / np.maximum(na, 1e-6)[..., None]
                alpha[y0:y1, x0:x1] = na
            else:
                canvas[y0:y1, x0:x1] = _blend_pixelwise(dst, col if col is not None else color, sub, mode)
                alpha[y0:y1, x0:x1] = np.clip(a_sub + sub * (1.0 - a_sub), 0.0, 1.0)

    if typ == "fill":
        kind = str(op.get("kind", "solid")).lower()
        if kind == "solid":
            color = _rgb(op.get("color", [0, 0, 0]), "fill.color")
            put(color, np.ones((ctx.Hs, ctx.Ws), np.float32))
        elif kind in ("linear", "radial", "conic"):
            stops = op.get("stops")
            if not stops:
                raise PaintError("fill gradient needs stops")
            g = {"stops": stops}
            if kind == "linear":
                g["p0"] = op.get("p0") or [0.0, 0.0]
                g["p1"] = op.get("p1") or [1.0, 1.0]
            elif kind == "radial":
                g["center"] = op.get("center") or [0.5, 0.5]
                g["radius"] = op.get("radius", 0.7)
            else:  # conic
                cx, cy = (op.get("center") or [0.5, 0.5])
                xx, yy = ctx.grid()
                t = (np.arctan2(yy - cy, xx - cx) / (2.0 * math.pi) + float(op.get("angle", 0.0)) / 360.0) % 1.0
                field = _sample_stops(stops, t)
                put(field, np.ones((ctx.Hs, ctx.Ws), np.float32))
                return canvas, alpha
            field = ctx.grad_field(g)
            put(field, np.ones((ctx.Hs, ctx.Ws), np.float32))
        else:
            raise PaintError(f"unknown fill kind {kind!r} (solid, linear, radial, conic)")
        return canvas, alpha

    if typ in ("ellipse", "rect", "polygon"):
        if typ == "ellipse":
            cov = _ellipse_cov(ctx, float(op["cx"]), float(op["cy"]), float(op["rx"]), float(op["ry"]),
                               float(op.get("angle", 0.0)))
        elif typ == "rect":
            cov = _rect_cov(ctx, float(op["cx"]), float(op["cy"]), float(op["w"]), float(op["h"]),
                            float(op.get("angle", 0.0)), float(op.get("radius", 0.0)))
        else:
            cov = _polygon_cov(ctx, op.get("points") or [])
        soft = float(op.get("soft", 0.0))
        if soft > 0:
            cov = _blur_arr(cov, soft * ctx.min_side)
        if op.get("grad"):
            color = ctx.grad_field(op["grad"])
        else:
            color = _rgb(op.get("color", [1, 1, 1]), f"{typ}.color")
        put(color, cov)
        return canvas, alpha

    if typ == "line":
        w_px = max(1.0, float(op.get("width", 0.01)) * ctx.min_side)
        cov = _line_mask_pil(ctx, op.get("points") or [], w_px, bool(op.get("closed", False)))
        soft = float(op.get("soft", 0.0))
        if soft > 0:
            cov = _blur_arr(cov, soft * ctx.min_side)
        put(_rgb(op.get("color", [1, 1, 1]), "line.color"), cov)
        return canvas, alpha

    if typ == "dots":
        pts = op.get("pts") or []
        cols = op.get("colors")
        soft = float(op.get("soft", 0.0))
        for i, p in enumerate(pts):
            cx, cy, r = float(p[0]), float(p[1]), float(p[2])
            rx_p = max(r * ctx.Ws, 0.4)
            ry_p = max(r * ctx.Hs, 0.4)
            cxp, cyp = cx * ctx.Ws, cy * ctx.Hs
            pad = 2.0
            x0 = int(max(0, math.floor(cxp - rx_p - pad)))
            x1 = int(min(ctx.Ws, math.ceil(cxp + rx_p + pad) + 1))
            y0 = int(max(0, math.floor(cyp - ry_p - pad)))
            y1 = int(min(ctx.Hs, math.ceil(cyp + ry_p + pad) + 1))
            if x1 <= x0 or y1 <= y0:
                continue
            xs = ctx.pxx[y0:y1, x0:x1] - cxp
            ys = ctx.pyy[y0:y1, x0:x1] - cyp
            d = np.sqrt((xs / rx_p) ** 2 + (ys / ry_p) ** 2)
            cov = np.clip((1.0 - d) * min(rx_p, ry_p) + 0.5, 0.0, 1.0)
            if soft > 0:
                cov = _blur_arr(cov, max(0.3, soft * ctx.min_side * 0.25))
            if cols is None:
                col = _rgb(op.get("color") or [1, 1, 1], "dots.color")
            elif len(cols) == 1:
                col = _rgb(cols[0], "dots.colors[0]")
            else:
                col = _rgb(cols[i % len(cols)], "dots.colors")
            sub = canvas[y0:y1, x0:x1]
            if alpha is None:
                canvas[y0:y1, x0:x1] = _blend_pixelwise(sub, col, cov * opacity, blend)
            else:
                a_sub = alpha[y0:y1, x0:x1]
                c2 = cov * opacity
                na = a_sub * (1.0 - c2) + c2
                num = sub * (a_sub * (1.0 - c2))[..., None] + col[None, None, :] * c2[..., None]
                canvas[y0:y1, x0:x1] = num / np.maximum(na, 1e-6)[..., None]
                alpha[y0:y1, x0:x1] = na
        return canvas, alpha

    if typ in ("blob", "glow"):
        cx, cy = float(op["cx"]), float(op["cy"])
        if typ == "glow":
            rx = ry = float(op["radius"])
        else:
            rx, ry = float(op["rx"]), float(op["ry"])
        dx = ctx.xx - cx
        dy = ctx.yy - cy
        ang = float(op.get("angle", 0.0))
        if abs(ang) > 1e-6:
            a = math.radians(ang)
            c, s = math.cos(a), math.sin(a)
            u = dx * c + dy * s
            v = -dx * s + dy * c
        else:
            u, v = dx, dy
        d2 = (u / max(rx, 1e-6)) ** 2 + (v / max(ry, 1e-6)) ** 2
        g = np.exp(-d2 * float(op.get("power", 2.0))).astype(np.float32)
        color = _rgb(op.get("color", [1, 1, 1]), f"{typ}.color")
        strength = float(np.clip(op.get("strength", 0.5), 0.0, 4.0)) * opacity
        mode = str(op.get("mode", "normal" if typ == "blob" else "add")).lower()
        if mode == "normal":
            put(color, g * strength)
        elif mode == "add":
            put(color, g * strength, mode="add")
        elif mode == "multiply":
            put(color, g * strength, mode="multiply")
        elif mode == "screen":
            put(color, g * strength, mode="screen")
        else:
            raise PaintError(f"unknown blob mode {mode!r}")
        return canvas, alpha

    if typ == "text":
        _text_op(canvas, op, ctx, put)
        return canvas, alpha

    if typ == "noise":
        from zero_image.visual.mathutil import fbm2
        scale = float(op.get("scale", 4.0))
        octaves = int(np.clip(op.get("octaves", 4), 1, 8))
        seed = float(op.get("seed", 0.0))
        amount = float(op.get("amount", 0.05)) * opacity
        n = fbm2(ctx.xx * scale * 2.0, ctx.yy * scale * 2.0, octaves, seed)
        n = np.clip((n - 0.5) * 2.0 * float(op.get("contrast", 1.0)) + 0.5, 0.0, 1.0)
        delta = (n - 0.5) * 2.0 * amount
        col = op.get("color")
        cc = _rgb(col, "noise.color") if col is not None else None
        mode = str(op.get("mode", "add")).lower()
        if mode == "multiply":
            canvas = np.clip(canvas * (1.0 + delta[..., None]), 0.0, 1.0)
        else:
            if cc is not None:
                canvas = np.clip(canvas + delta[..., None] * cc[None, None, :], 0.0, 1.0)
            else:
                canvas = np.clip(canvas + delta[..., None], 0.0, 1.0)
        return canvas, alpha

    if typ == "grain":
        rng = np.random.default_rng(int(op.get("seed", 0)))
        amount = float(op.get("amount", 0.01))
        n = rng.normal(0.0, amount, (ctx.Hs, ctx.Ws, 1)).astype(np.float32)
        canvas = np.clip(canvas + n, 0.0, 1.0)
        return canvas, alpha

    if typ == "vignette":
        amount = float(op.get("amount", 0.3))
        inner = float(op.get("inner", 0.45))
        outer = float(op.get("outer", 1.0))
        xx, yy = ctx.grid()
        d = np.sqrt(((xx - 0.5) * 2.0) ** 2 + ((yy - 0.5) * 2.0) ** 2) / math.sqrt(2.0)
        t = np.clip((d - inner) / max(outer - inner, 1e-6), 0.0, 1.0)
        v = 1.0 - amount * t * t * (3.0 - 2.0 * t)
        return np.clip(canvas * v[..., None], 0.0, 1.0), alpha

    if typ == "grade":
        exp = float(op.get("exposure", 0.0))
        con = float(op.get("contrast", 1.0))
        sat = float(op.get("saturation", 1.0))
        temp = float(op.get("temperature", 0.0))
        img = canvas * (2.0 ** exp)
        if con != 1.0:
            img = (img - 0.5) * con + 0.5
        if sat != 1.0:
            lum = (0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2])[..., None]
            img = lum + (img - lum) * sat
        if temp != 0.0:
            img = img + np.array([temp, 0.0, -temp], np.float32)[None, None, :] * 0.25
        return np.clip(img, 0.0, 1.0).astype(np.float32), alpha

    if typ == "blur":
        sigma = float(op.get("sigma", 2.0))
        if sigma > 0:
            canvas = _blur_arr(canvas, sigma)
            if alpha is not None:
                alpha = _blur_arr(alpha, sigma)
        return canvas, alpha

    if typ == "layer":
        return _apply_layer(canvas, op, ctx, alpha)

    raise PaintError(f"unknown op {typ!r}")


def _text_op(canvas: np.ndarray, op: dict[str, Any], ctx: _Ctx, put) -> None:
    txt = str(op.get("text", ""))
    if not txt:
        return
    size_px = max(4, int(round(float(op.get("size", 0.1)) * ctx.min_side)))
    font = _load_font(size_px, str(op.get("font", "sans")), bool(op.get("bold", False)))
    # measure
    tmp = Image.new("L", (8, 8), 0)
    d0 = ImageDraw.Draw(tmp)
    try:
        bbox = d0.textbbox((0, 0), txt, font=font)
    except Exception:  # noqa: BLE001
        bbox = (0, 0, len(txt) * size_px // 2, size_px)
    tw, th = max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
    pad = max(4, size_px // 4)
    im = Image.new("L", (tw + 2 * pad, th + 2 * pad), 0)
    ImageDraw.Draw(im).text((pad - bbox[0], pad - bbox[1]), txt, fill=255, font=font)
    if abs(float(op.get("angle", 0.0))) > 1e-3:
        im = im.rotate(-float(op["angle"]), resample=Image.BICUBIC, expand=True)
    mask = np.asarray(im, np.float32) / 255.0
    mh, mw = mask.shape
    anchor = str(op.get("anchor", "mm"))
    cx = float(op.get("x", 0.5)) * ctx.Ws
    cy = float(op.get("y", 0.5)) * ctx.Hs
    if anchor[0] == "l":
        x0 = cx - pad
    elif anchor[0] == "r":
        x0 = cx - mw + pad
    else:
        x0 = cx - mw / 2.0
    if anchor[-1] == "t":
        y0 = cy - pad
    elif anchor[-1] == "b":
        y0 = cy - mh + pad
    else:
        y0 = cy - mh / 2.0
    x0i, y0i = int(round(x0)), int(round(y0))
    xa, xb = max(0, x0i), min(ctx.Ws, x0i + mw)
    ya, yb = max(0, y0i), min(ctx.Hs, y0i + mh)
    if xb <= xa or yb <= ya:
        return
    sub = mask[ya - y0i:yb - y0i, xa - x0i:xb - x0i]
    cov = np.zeros((ctx.Hs, ctx.Ws), np.float32)
    cov[ya:yb, xa:xb] = sub
    put(_rgb(op.get("color", [1, 1, 1]), "text.color"), cov)


_FONT_CACHE: dict[tuple[str, bool], str | None] = {}
_FONT_CANDIDATES = {
    "sans": ["arial.ttf", "Arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"],
    "sans_bold": ["arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"],
    "serif": ["times.ttf", "Times New Roman.ttf", "DejaVuSerif.ttf", "LiberationSerif-Regular.ttf"],
    "serif_bold": ["timesbd.ttf", "DejaVuSerif-Bold.ttf", "LiberationSerif-Bold.ttf"],
    "mono": ["cour.ttf", "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf"],
}


def _load_font(size_px: int, family: str = "sans", bold: bool = False):
    fam = str(family).lower()
    key = fam + ("_bold" if bold else "")
    cands = _FONT_CANDIDATES.get(key) or _FONT_CANDIDATES.get(fam) or _FONT_CANDIDATES["sans"]
    if key not in _FONT_CACHE:
        found = None
        for base in (r"C:\Windows\Fonts", "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/liberation",
                     "/Library/Fonts", "/System/Library/Fonts"):
            for name in cands:
                p = base + "/" + name
                try:
                    ImageFont.truetype(p, 10)
                    found = p
                    break
                except Exception:  # noqa: BLE001
                    continue
            if found:
                break
        _FONT_CACHE[key] = found
    path = _FONT_CACHE.get(key)
    try:
        if path:
            return ImageFont.truetype(path, size_px)
    except Exception:  # noqa: BLE001
        pass
    try:
        return ImageFont.load_default(size=size_px)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


def _apply_layer(canvas: np.ndarray, op: dict[str, Any], ctx: _Ctx, alpha: np.ndarray | None):
    sub_ops = op.get("ops") or []
    if not isinstance(sub_ops, list):
        raise PaintError("layer.ops must be a list")
    opacity = float(np.clip(op.get("opacity", 1.0), 0.0, 1.0))
    blur_s = float(op.get("blur", 0.0))
    blend = str(op.get("blend", "normal")).lower()
    base = str(op.get("base", "transparent")).lower()
    mask = _mask_shape(op.get("mask"), ctx)

    if base == "canvas":
        sub = canvas.copy()
        sub_a = None
        for sop in sub_ops:
            sub, sub_a = _apply_op(sub, sop, ctx, None)
        if blur_s > 0:
            sub = _blur_arr(sub, blur_s)
        eff = mask * opacity
        if alpha is None:
            canvas = _blend_pixelwise(canvas, sub, eff, blend)
        else:
            # inside a transparent layer: treat as normal blend of the filtered copy
            na = alpha * (1.0 - eff) + eff
            num = canvas * (alpha * (1.0 - eff))[..., None] + sub * eff[..., None]
            canvas = num / np.maximum(na, 1e-6)[..., None]
            alpha = na
        return canvas.astype(np.float32), (alpha.astype(np.float32) if alpha is not None else None)

    # transparent group
    rgb = np.zeros_like(canvas)
    a = np.zeros((ctx.Hs, ctx.Ws), np.float32)
    for sop in sub_ops:
        rgb, a = _apply_op(rgb, sop, ctx, a)
    if blur_s > 0:
        rgb = _blur_arr(rgb, blur_s)
        a = _blur_arr(a, blur_s)
    eff = np.clip(a * mask * opacity, 0.0, 1.0)
    if alpha is None:
        if blend == "normal":
            canvas = canvas * (1.0 - eff[..., None]) + rgb * eff[..., None]
        elif blend == "add":
            canvas = canvas + rgb * eff[..., None]
        else:
            canvas = _blend_pixelwise(canvas, rgb, eff, blend)
    else:
        na = alpha + eff * (1.0 - alpha)
        num = canvas * alpha[..., None] + rgb * eff[..., None]
        canvas = num / np.maximum(na, 1e-6)[..., None]
        alpha = na
    return np.clip(canvas, 0.0, 1.0).astype(np.float32), (alpha.astype(np.float32) if alpha is not None else None)


# ----------------------------------------------------------------------------------------------- validation
def _validate_ops(ops: Any, depth: int = 0) -> list[dict[str, Any]]:
    if not isinstance(ops, list):
        raise PaintError("ops must be a list")
    if len(ops) > MAX_OPS:
        raise PaintError(f"too many ops ({len(ops)} > {MAX_OPS})")
    for i, op in enumerate(ops):
        if not isinstance(op, dict):
            raise PaintError(f"op {i} must be an object")
        typ = str(op.get("op", "")).lower()
        if typ not in ("fill", "ellipse", "rect", "polygon", "line", "dots", "blob", "glow", "text", "noise",
                       "grain", "vignette", "grade", "blur", "layer"):
            raise PaintError(f"op {i}: unknown op {typ!r}")
        if typ == "layer":
            if depth >= MAX_DEPTH:
                raise PaintError("layers are nested too deeply")
            _validate_ops(op.get("ops") or [], depth + 1)
    return ops


def render_paint(spec: dict[str, Any], *, quality: str = "standard") -> tuple[Image.Image, dict[str, Any]]:
    """Rasterise a paint specification (``{"width", "height", "ops"}``) into an sRGB PNG + diagnostics."""
    t0 = time.time()
    if not isinstance(spec, dict):
        raise PaintError("paint spec must be an object")
    W = int(spec.get("width", 512))
    H = int(spec.get("height", 512))
    if not (16 <= W <= MAX_SIDE and 16 <= H <= MAX_SIDE):
        raise PaintError(f"width and height must be in [16, {MAX_SIDE}]")
    ops = _validate_ops(spec.get("ops") or [])
    ss = int(QUALITY_SS.get(str(quality).lower(), 2))
    while ss > 1 and W * H * ss * ss > 2_600_000:
        ss -= 1
    ctx = _Ctx(W, H, ss)
    canvas = np.zeros((ctx.Hs, ctx.Ws, 3), np.float32)
    alpha = None
    for i, op in enumerate(ops):
        try:
            canvas, alpha = _apply_op(canvas, op, ctx, alpha)
        except PaintError as exc:
            raise PaintError(f"op {i} ({op.get('op')}): {exc}") from exc
    canvas = np.clip(canvas, 0.0, 1.0)
    pil = Image.fromarray((canvas * 255.0 + 0.5).astype(np.uint8), mode="RGB")
    if ss > 1:
        pil = pil.resize((W, H), Image.LANCZOS)
    out = np.asarray(pil, np.float32) / 255.0
    lum = 0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]
    gx = np.abs(np.diff(lum, axis=1)).mean() if W > 1 else 0.0
    gy = np.abs(np.diff(lum, axis=0)).mean() if H > 1 else 0.0
    sat = float((out.max(-1) - out.min(-1)).mean())
    rg = out[..., 0] - out[..., 1]
    yb = 0.5 * (out[..., 0] + out[..., 1]) - out[..., 2]
    colorful = float(math.sqrt(float(rg.std()) ** 2 + float(yb.std()) ** 2) + 0.3 * math.sqrt(float(rg.mean()) ** 2 + float(yb.mean()) ** 2))
    diag = {
        "width": W, "height": H, "quality": str(quality).lower(), "supersample": ss, "ops": len(ops),
        "mean_luminance": round(float(lum.mean()), 4), "std_luminance": round(float(lum.std()), 4),
        "mean_saturation": round(sat, 4), "edge_density": round(float(gx + gy), 4),
        "colorfulness": round(colorful, 4),
        "clipped_highlights_fraction": round(float((out.max(-1) > 0.995).mean()), 4),
        "clipped_shadows_fraction": round(float((out.max(-1) < 0.005).mean()), 4),
        "render_seconds": round(time.time() - t0, 2),
        "ascii_preview": ascii_preview(out),
    }
    return pil, diag


def ascii_preview(rgb: np.ndarray, cols: int = 64) -> str:
    """A coarse luminance map so a non-visual model can sanity-check the layout."""
    h, w = rgb.shape[:2]
    rows = max(4, int(cols * (h / w) * 0.5))
    im = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).resize((cols, rows), Image.BILINEAR)
    a = np.asarray(im, np.float32) / 255.0
    lum = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    chars = " .:-=+*#%@"
    lines = []
    for y in range(rows):
        line = "".join(chars[min(9, int(float(lum[y, x]) * 9.99))] for x in range(cols))
        lines.append(line)
    return "\n".join(lines)


def run_paint_program(code: str, *, width: int = 512, height: int = 512, seed: int = 0,
                      timeout: float = 30.0) -> tuple[dict[str, Any], list[str]]:
    """Execute a sandboxed paint program (the LLM's instructions) → paint specification."""
    if not isinstance(code, str) or not code.strip():
        raise PaintError("paint program is empty")
    prelude = PAINT_PRELUDE + "\n" + PAINT_LIBRARY
    header = ("\nCANVAS_W = %d\nCANVAS_H = %d\nASPECT = %.6f\nSEED = %d\n"
              % (int(width), int(height), float(height) / float(width), int(seed)))
    footer = ("\npaint = {'width': %d, 'height': %d, 'ops': OPS}\n" % (int(width), int(height)))
    full = prelude + header + code + footer
    try:
        spec, printed = run_program_sandboxed(full, timeout=timeout, variable="paint")
    except SceneProgramError as exc:
        raise PaintError(str(exc)) from exc
    return spec, printed
