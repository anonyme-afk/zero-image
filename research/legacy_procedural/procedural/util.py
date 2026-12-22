"""Shared helpers for procedural generators: masks, gradient fills, glows, shading."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np

from zero_image.rendering.canvas import Canvas
from zero_image.rendering.color import RGB, mix, shade, clamp01, gradient_ramp, saturate
from zero_image.rendering.palette import Palette

if TYPE_CHECKING:
    from zero_image.text.scene_spec import SceneSpec


@dataclass
class RenderContext:
    """Everything a generator needs to paint coherently in one scene."""

    canvas: Canvas
    palette: Palette
    spec: "SceneSpec"
    rng: np.random.Generator
    detail: float = 1.0
    horizon: float = 0.62
    style: str = "photorealistic"
    quality: str = "balanced"
    light_pos: tuple[float, float] = (0.72, 0.22)
    state: dict = field(default_factory=dict)

    @property
    def w(self) -> int:
        return self.canvas.w

    @property
    def h(self) -> int:
        return self.canvas.h

    @property
    def light(self) -> RGB:
        return self.palette.light

    @property
    def night(self) -> bool:
        return self.palette.darkness > 0.6

    def lit(self, c: RGB, amount: float = 0.25) -> RGB:
        return mix(c, self.palette.light, amount)

    def dark(self, c: RGB, amount: float = 0.4) -> RGB:
        return mix(shade(c, 0.55), self.palette.shadow, amount)

    def atmos(self, c: RGB, depth: float) -> RGB:
        """Aerial perspective: depth 0 = far (fog), 1 = near (clear)."""
        return mix(self.palette.fog, c, clamp01(depth))

    def sub_rng(self, *salt) -> np.random.Generator:
        from zero_image.engine.rng import derive_seed

        return np.random.default_rng(derive_seed(int(self.spec.seed), *salt))


# ----------------------------------------------------------------------- masks
def poly_mask(cv: Canvas, pts, feather: float = 0.7) -> np.ndarray:
    p = cv._pts_px(pts)
    m = np.zeros((cv.h, cv.w), dtype=np.uint8)
    cv2.fillPoly(m, [np.round(p).astype(np.int32)], 255, lineType=cv2.LINE_AA)
    out = m.astype(np.float32) / 255.0
    if feather > 0:
        k = int(max(1, round(feather * 2 + 1))) | 1
        out = cv2.GaussianBlur(out, (k, k), feather * 0.5)
    return out


def ellipse_mask(cv: Canvas, cx: float, cy: float, rx: float, ry: float, angle: float = 0.0,
                 feather: float = 0.7) -> np.ndarray:
    m = np.zeros((cv.h, cv.w), dtype=np.uint8)
    center = (int(round(cx * cv.w * 16)), int(round(cy * cv.h * 16)))
    axes = (max(1, int(round(rx * cv.w * 16))), max(1, int(round(ry * cv.h * 16))))
    cv2.ellipse(m, center, axes, float(angle), 0, 360, 255, -1, lineType=cv2.LINE_AA, shift=4)
    out = m.astype(np.float32) / 255.0
    if feather > 0:
        k = int(max(1, round(feather * 2 + 1))) | 1
        out = cv2.GaussianBlur(out, (k, k), feather * 0.5)
    return out


def radial_mask(cv: Canvas, cx: float, cy: float, rx: float, ry: float | None = None, power: float = 1.0) -> np.ndarray:
    if ry is None:
        ry = rx
    yy, xx = np.mgrid[0:cv.h, 0:cv.w].astype(np.float32)
    dx = (xx / cv.w - cx) / max(rx, 1e-4)
    dy = (yy / cv.h - cy) / max(ry, 1e-4)
    d = np.sqrt(dx * dx + dy * dy)
    return np.clip(1.0 - d, 0.0, 1.0) ** power


def mask_gradient(cv: Canvas, mask: np.ndarray, c_top: RGB, c_bottom: RGB, opacity: float = 1.0,
                  bounds: tuple[float, float, float, float] | None = None, mode: str = "normal") -> None:
    """Fill a mask with a vertical gradient (bounded or full canvas)."""
    if bounds is None:
        ys = np.where(mask.max(axis=1) > 0.01)[0]
        if len(ys) == 0:
            return
        y0, y1 = int(ys[0]), int(ys[-1]) + 1
    else:
        y0, y1 = int(bounds[1] * cv.h), int(bounds[3] * cv.h)
    y0, y1 = max(0, y0), min(cv.h, y1)
    if y1 <= y0:
        return
    ramp = gradient_ramp([c_top, c_bottom], y1 - y0)[:, None, :]
    arr = np.empty((cv.h, cv.w, 3), dtype=np.float32)
    arr[:] = c_top
    arr[y0:y1] = ramp
    if y1 < cv.h:
        arr[y1:] = c_bottom
    cv.paint_mask(mask, arr, opacity, mode)


def mask_gradient_h(cv: Canvas, mask: np.ndarray, c_left: RGB, c_right: RGB, opacity: float = 1.0,
                    mode: str = "normal") -> None:
    xs = np.where(mask.max(axis=0) > 0.01)[0]
    if len(xs) == 0:
        return
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    ramp = gradient_ramp([c_left, c_right], x1 - x0)[None, :, :]
    arr = np.empty((cv.h, cv.w, 3), dtype=np.float32)
    arr[:] = c_left
    arr[:, x0:x1] = ramp
    if x1 < cv.w:
        arr[:, x1:] = c_right
    cv.paint_mask(mask, arr, opacity, mode)


def soft_shadow(cv: Canvas, cx: float, cy: float, rx: float, ry: float, opacity: float = 0.4,
                color: RGB = (0.02, 0.03, 0.08)) -> None:
    m = radial_mask(cv, cx, cy, rx, ry, power=1.4)
    cv.paint_mask(m, color, opacity, "normal")


def glow(cv: Canvas, cx: float, cy: float, radius: float, color: RGB, strength: float = 0.5,
         mode: str = "screen", power: float = 2.2, aspect: float = 1.0) -> None:
    # radial_mask expects rx in canvas-width units and ry in canvas-height units
    m = radial_mask(cv, cx, cy, radius * (cv.h / cv.w), radius * aspect, power=power)
    cv.paint_mask(m, color, strength, mode)


def light_gradient(c: RGB, pal: Palette, amount: float = 0.35) -> tuple[RGB, RGB]:
    """Return (lit colour, shadow colour) for shading a shape."""
    hi = mix(c, pal.light, amount)
    lo = mix(shade(c, 0.5), pal.shadow, 0.45)
    return hi, lo


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else hi if v > hi else v


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def bezier(p0, p1, p2, p3, n: int = 24) -> list[tuple[float, float]]:
    pts = []
    for i in range(n + 1):
        t = i / n
        mt = 1 - t
        x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
        y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def smooth_closed_blob(cx: float, cy: float, rx: float, ry: float, n: int = 28, wobble: float = 0.0,
                       rng: np.random.Generator | None = None, phase: float = 0.0) -> list[tuple[float, float]]:
    """Closed smooth polygon (approximate ellipse with optional organic wobble)."""
    pts = []
    for i in range(n):
        a = 2 * np.pi * i / n + phase
        r = 1.0
        if wobble > 0 and rng is not None:
            r += wobble * np.sin(a * 3 + rng.uniform(0, 0.8)) * 0.5 + wobble * np.sin(a * 5 + rng.uniform(0, 0.8)) * 0.3
        pts.append((cx + np.cos(a) * rx * r, cy + np.sin(a) * ry * r))
    return pts
