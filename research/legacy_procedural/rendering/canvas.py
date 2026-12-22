"""Float32 RGBA canvas with normalised coordinates, anti-aliased vector primitives,
blend modes and layer compositing.

All public drawing methods take coordinates normalised to the canvas: x in [0,1] left→right,
y in [0,1] top→bottom.  Line widths are fractions of the canvas height.  This makes every
generator resolution-independent and lets the synthesizer supersample transparently.
"""

from __future__ import annotations

import cv2
import numpy as np

from zero_image.rendering.color import RGB, clamp01, mix

BLEND_MODES = ("normal", "add", "screen", "multiply", "overlay", "softlight", "lighten", "darken")


def _blend(dst: np.ndarray, src: np.ndarray, a: np.ndarray, mode: str) -> np.ndarray:
    """Blend src over dst with per-pixel alpha a (H,W) and a blend mode. Returns new rgb."""
    a3 = a[..., None]
    if mode == "normal":
        return dst * (1 - a3) + src * a3
    if mode == "add":
        return np.clip(dst + src * a3, 0.0, 1.0)
    if mode == "screen":
        return 1.0 - (1.0 - dst) * (1.0 - src * a3)
    if mode == "multiply":
        return dst * (1 - a3) + dst * src * a3
    if mode == "overlay":
        lo = 2 * dst * src
        hi = 1 - 2 * (1 - dst) * (1 - src)
        blended = np.where(dst < 0.5, lo, hi)
        return dst * (1 - a3) + blended * a3
    if mode == "softlight":
        blended = (1 - 2 * src) * dst * dst + 2 * src * dst
        return dst * (1 - a3) + blended * a3
    if mode == "lighten":
        return np.maximum(dst, dst * (1 - a3) + src * a3)
    if mode == "darken":
        return np.minimum(dst, dst * (1 - a3) + src * a3)
    raise ValueError(f"Unknown blend mode {mode!r}")


class Canvas:
    """A float32 image with colour (H,W,3) and alpha (H,W)."""

    __slots__ = ("w", "h", "rgb", "alpha")

    def __init__(self, w: int, h: int, bg: RGB | None = None, transparent: bool = False):
        self.w, self.h = int(w), int(h)
        self.rgb = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if transparent:
            self.alpha = np.zeros((self.h, self.w), dtype=np.float32)
        else:
            self.alpha = np.ones((self.h, self.w), dtype=np.float32)
            if bg is not None:
                self.rgb[:] = np.asarray(bg, dtype=np.float32)

    # ------------------------------------------------------------------ utils
    def clone(self) -> "Canvas":
        c = Canvas(self.w, self.h, transparent=True)
        c.rgb = self.rgb.copy()
        c.alpha = self.alpha.copy()
        return c

    def _px(self, x: float, y: float) -> tuple[float, float]:
        return x * self.w, y * self.h

    def _pts_px(self, pts: np.ndarray | list[tuple[float, float]]) -> np.ndarray:
        p = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
        return np.stack([p[:, 0] * self.w, p[:, 1] * self.h], axis=1)

    def _paint_mask(self, mask: np.ndarray, color: RGB | np.ndarray, opacity: float = 1.0, mode: str = "normal") -> None:
        if opacity <= 0:
            return
        a = np.clip(mask * opacity, 0.0, 1.0).astype(np.float32)
        if a.max() <= 0:
            return
        col = np.asarray(color, dtype=np.float32)
        if col.ndim == 1:
            col = col[None, None, :]
        if self.alpha.min() > 0.999:
            self.rgb = _blend(self.rgb, np.broadcast_to(col, self.rgb.shape), a, mode).astype(np.float32)
        else:
            A = self.alpha
            if mode == "normal":
                out_a = a + A * (1 - a)
                num = col * a[..., None] + self.rgb * (A * (1 - a))[..., None]
                self.rgb = np.where(out_a[..., None] > 1e-6, num / np.maximum(out_a[..., None], 1e-6), 0).astype(np.float32)
                self.alpha = np.clip(out_a, 0, 1).astype(np.float32)
            else:
                blended = _blend(self.rgb, np.broadcast_to(col, self.rgb.shape), a, mode)
                out_a = a + A * (1 - a)
                self.rgb = np.where(out_a[..., None] > 1e-6, (blended * A[..., None] + self.rgb * (1 - A[..., None]) * 0) / np.maximum(out_a[..., None], 1e-6), 0).astype(np.float32)
                self.alpha = np.clip(out_a, 0, 1).astype(np.float32)

    # --------------------------------------------------------------- gradients
    def fill(self, color: RGB, opacity: float = 1.0, mode: str = "normal") -> None:
        mask = np.ones((self.h, self.w), dtype=np.float32)
        self._paint_mask(mask, color, opacity, mode)

    def gradient(
        self,
        stops: list[RGB],
        direction: str = "vertical",
        bounds: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        opacity: float = 1.0,
        mode: str = "normal",
        mask: np.ndarray | None = None,
    ) -> None:
        """Linear gradient over a normalised rect (x0,y0,x1,y1)."""
        from zero_image.rendering.color import gradient_ramp

        x0, y0, x1, y1 = bounds
        px0, px1 = int(round(x0 * self.w)), int(round(x1 * self.w))
        py0, py1 = int(round(y0 * self.h)), int(round(y1 * self.h))
        px0, px1 = max(0, px0), min(self.w, px1)
        py0, py1 = max(0, py0), min(self.h, py1)
        if px1 <= px0 or py1 <= py0:
            return
        bw, bh = px1 - px0, py1 - py0
        if direction == "vertical":
            ramp = gradient_ramp(stops, bh)[:, None, :]
            arr = np.broadcast_to(ramp, (bh, bw, 3)).astype(np.float32)
        elif direction == "horizontal":
            ramp = gradient_ramp(stops, bw)[None, :, :]
            arr = np.broadcast_to(ramp, (bh, bw, 3)).astype(np.float32)
        elif direction == "diagonal":
            yy = np.linspace(0, 1, bh, dtype=np.float32)[:, None]
            xx = np.linspace(0, 1, bw, dtype=np.float32)[None, :]
            t = np.clip((yy + xx) * 0.5, 0, 1).ravel()
            idx = (t * (len(stops) - 1) if len(stops) > 1 else np.zeros_like(t))
            arr_stops = np.asarray(stops, dtype=np.float32)
            i0 = np.floor(idx).astype(int)
            i1 = np.minimum(i0 + 1, len(arr_stops) - 1)
            f = (idx - i0)[:, None].astype(np.float32)
            arr = (arr_stops[i0] * (1 - f) + arr_stops[i1] * f).reshape(bh, bw, 3).astype(np.float32)
        else:
            raise ValueError(direction)
        full = np.zeros((self.h, self.w, 3), dtype=np.float32)
        full[py0:py1, px0:px1] = arr
        if mask is None:
            m = np.zeros((self.h, self.w), dtype=np.float32)
            m[py0:py1, px0:px1] = 1.0
        else:
            m = mask
        self._paint_mask(m, full, opacity, mode)

    def radial_glow(self, cx: float, cy: float, radius: float, color: RGB, strength: float = 0.6,
                    mode: str = "screen", power: float = 2.0) -> None:
        """Soft radial light (radius normalised to the larger canvas dimension)."""
        r = radius * max(self.w, self.h)
        px, py = cx * self.w, cy * self.h
        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        d = np.sqrt((xx - px) ** 2 + (yy - py) ** 2) / max(r, 1e-3)
        m = np.clip(1.0 - d, 0.0, 1.0) ** power
        self._paint_mask(m, color, strength, mode)

    # ---------------------------------------------------------------- primitives
    def paint_mask(self, mask: np.ndarray, color: RGB | np.ndarray, opacity: float = 1.0, mode: str = "normal") -> None:
        self._paint_mask(mask, color, opacity, mode)

    def polygon(self, pts, color: RGB, opacity: float = 1.0, mode: str = "normal", feather: float = 0.7) -> None:
        p = self._pts_px(pts)
        mask = np.zeros((self.h, self.w), dtype=np.uint8)
        cv2.fillPoly(mask, [np.round(p).astype(np.int32)], 255, lineType=cv2.LINE_AA)
        m = mask.astype(np.float32) / 255.0
        if feather > 0:
            k = int(max(1, round(feather * 2 + 1))) | 1
            m = cv2.GaussianBlur(m, (k, k), feather * 0.5)
        self._paint_mask(m, color, opacity, mode)

    def polyline(self, pts, color: RGB, width: float, opacity: float = 1.0, closed: bool = False,
                 mode: str = "normal", feather: float = 0.5, rounded: bool = True) -> None:
        p = self._pts_px(pts)
        wpx = max(1, int(round(width * self.h)))
        mask = np.zeros((self.h, self.w), dtype=np.uint8)
        cv2.polylines(mask, [np.round(p * 16).astype(np.int32)], closed, 255, thickness=wpx,
                      lineType=cv2.LINE_AA, shift=4)
        if rounded:
            for q in p:
                cv2.circle(mask, (int(round(q[0] * 16)), int(round(q[1] * 16))), max(1, wpx // 2), 255, -1,
                           lineType=cv2.LINE_AA, shift=4)
        m = mask.astype(np.float32) / 255.0
        if feather > 0:
            k = int(max(1, round(feather * 2 + 1))) | 1
            m = cv2.GaussianBlur(m, (k, k), feather * 0.4)
        self._paint_mask(m, color, opacity, mode)

    def line(self, x1: float, y1: float, x2: float, y2: float, color: RGB, width: float,
             opacity: float = 1.0, mode: str = "normal") -> None:
        self.polyline([(x1, y1), (x2, y2)], color, width, opacity, False, mode)

    def ellipse(self, cx: float, cy: float, rx: float, ry: float, color: RGB, angle: float = 0.0,
                opacity: float = 1.0, mode: str = "normal", feather: float = 0.7) -> None:
        mask = np.zeros((self.h, self.w), dtype=np.uint8)
        center = (int(round(cx * self.w * 16)), int(round(cy * self.h * 16)))
        axes = (max(1, int(round(rx * self.w * 16))), max(1, int(round(ry * self.h * 16))))
        cv2.ellipse(mask, center, axes, float(angle), 0, 360, 255, -1, lineType=cv2.LINE_AA, shift=4)
        m = mask.astype(np.float32) / 255.0
        if feather > 0:
            k = int(max(1, round(feather * 2 + 1))) | 1
            m = cv2.GaussianBlur(m, (k, k), feather * 0.5)
        self._paint_mask(m, color, opacity, mode)

    def circle(self, cx: float, cy: float, r: float, color: RGB, opacity: float = 1.0,
               mode: str = "normal", feather: float = 0.7) -> None:
        # keep circles round regardless of aspect ratio: r is relative to canvas height
        self.ellipse(cx, cy, r * self.h / self.w, r, color, opacity=opacity, mode=mode, feather=feather)

    def ellipse_stroke(self, cx: float, cy: float, rx: float, ry: float, color: RGB, width: float,
                       angle: float = 0.0, opacity: float = 1.0, mode: str = "normal") -> None:
        mask = np.zeros((self.h, self.w), dtype=np.uint8)
        center = (int(round(cx * self.w * 16)), int(round(cy * self.h * 16)))
        axes = (max(1, int(round(rx * self.w * 16))), max(1, int(round(ry * self.h * 16))))
        cv2.ellipse(mask, center, axes, float(angle), 0, 360, 255, max(1, int(round(width * self.h))),
                    lineType=cv2.LINE_AA, shift=4)
        m = mask.astype(np.float32) / 255.0
        m = cv2.GaussianBlur(m, (3, 3), 0.4)
        self._paint_mask(m, color, opacity, mode)

    def rect(self, x0: float, y0: float, x1: float, y1: float, color: RGB, opacity: float = 1.0,
             mode: str = "normal", feather: float = 0.6) -> None:
        self.polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], color, opacity, mode, feather)

    def rounded_rect(self, x0: float, y0: float, x1: float, y1: float, radius: float, color: RGB,
                     opacity: float = 1.0, mode: str = "normal", feather: float = 0.6) -> None:
        """Rounded rectangle in normalised coords; radius relative to height."""
        r = radius * self.h
        w, h = self.w, self.h
        mask = np.zeros((h, w), dtype=np.uint8)
        a = (int(round(x0 * w * 16)), int(round(y0 * h * 16)))
        b = (int(round(x1 * w * 16)), int(round(y1 * h * 16)))
        rad = max(0, int(round(r * 16)))
        if b[0] <= a[0] or b[1] <= a[1]:
            return
        # cv2.rectangle with rounding via lines + circles (shift=4)
        cv2.rectangle(mask, (a[0] + rad, a[1]), (b[0] - rad, b[1]), 255, -1, shift=4)
        cv2.rectangle(mask, (a[0], a[1] + rad), (b[0], b[1] - rad), 255, -1, shift=4)
        for cx, cy in ((a[0] + rad, a[1] + rad), (b[0] - rad, a[1] + rad), (a[0] + rad, b[1] - rad), (b[0] - rad, b[1] - rad)):
            cv2.circle(mask, (cx, cy), rad, 255, -1, shift=4)
        m = mask.astype(np.float32) / 255.0
        if feather > 0:
            k = int(max(1, round(feather * 2 + 1))) | 1
            m = cv2.GaussianBlur(m, (k, k), feather * 0.5)
        self._paint_mask(m, color, opacity, mode)

    # ------------------------------------------------------------- pixel arrays
    def paint_rgb(self, rgb_arr: np.ndarray, alpha: np.ndarray | None = None, opacity: float = 1.0,
                  mode: str = "normal") -> None:
        """Paint a full-canvas or region array (H,W,3) with optional alpha (H,W)."""
        if rgb_arr.shape[:2] != (self.h, self.w):
            rgb_arr = cv2.resize(rgb_arr, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            if alpha is not None:
                alpha = cv2.resize(alpha, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        if alpha is None:
            alpha = np.ones((self.h, self.w), dtype=np.float32)
        self._paint_mask(alpha.astype(np.float32), rgb_arr.astype(np.float32), opacity, mode)

    def composite(self, layer: "Canvas", opacity: float = 1.0, mode: str = "normal") -> None:
        """Composite another canvas (possibly transparent) onto this one."""
        if layer.w != self.w or layer.h != self.h:
            layer = layer.resize(self.w, self.h)
        a = layer.alpha * opacity
        if self.alpha.min() > 0.999:
            self.rgb = _blend(self.rgb, layer.rgb, a, mode).astype(np.float32)
        else:
            if mode == "normal":
                out_a = a + self.alpha * (1 - a)
                num = layer.rgb * a[..., None] + self.rgb * (self.alpha * (1 - a))[..., None]
                self.rgb = np.where(out_a[..., None] > 1e-6, num / np.maximum(out_a[..., None], 1e-6), 0).astype(np.float32)
                self.alpha = np.clip(out_a, 0, 1).astype(np.float32)
            else:
                blended = _blend(self.rgb, layer.rgb, a, mode)
                self.rgb = (blended * a[..., None] + self.rgb * (1 - a[..., None])).astype(np.float32)
                self.alpha = np.clip(a + self.alpha * (1 - a), 0, 1).astype(np.float32)

    def resize(self, w: int, h: int) -> "Canvas":
        c = Canvas(w, h, transparent=True)
        c.rgb = cv2.resize(self.rgb, (w, h), interpolation=cv2.INTER_AREA if w < self.w else cv2.INTER_LINEAR)
        c.alpha = cv2.resize(self.alpha, (w, h), interpolation=cv2.INTER_AREA if w < self.w else cv2.INTER_LINEAR)
        return c

    def downscale(self, factor: int) -> "Canvas":
        if factor <= 1:
            return self
        return self.resize(max(1, self.w // factor), max(1, self.h // factor))

    def blur(self, sigma_px: float) -> None:
        if sigma_px <= 0:
            return
        self.rgb = cv2.GaussianBlur(self.rgb, (0, 0), sigma_px)
        self.alpha = cv2.GaussianBlur(self.alpha, (0, 0), sigma_px)

    def to_uint8(self) -> np.ndarray:
        return (np.clip(self.rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    def to_pil(self):
        from PIL import Image

        return Image.fromarray(self.to_uint8(), mode="RGB")


def new_layer(w: int, h: int) -> Canvas:
    return Canvas(w, h, transparent=True)
