"""Image fusion, harmonisation and procedural completion primitives (numpy + OpenCV).

Implemented methods
-------------------
* alpha compositing with blend modes (normal, multiply, screen, add, overlay, soft-light);
* multiband (Laplacian pyramid) blending — Burt & Adelson, "A Multiresolution Spline with
  Application to Image Mosaicking" (1983);
* Poisson image editing / seamless cloning — Pérez, Gangnet & Blake (2003), via OpenCV
  ``seamlessClone`` (NORMAL_CLONE);
* colour transfer in Lab (Reinhard et al. statistics matching);
* exposure / contrast / saturation / temperature adjustments;
* procedural completion: gradients, haze, water band with sun glitter, soft shadows,
  additive glows, reflections, vignette, grain.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def clamp01(a: np.ndarray) -> np.ndarray:
    return np.clip(a, 0.0, 1.0)


def to_u8(a: np.ndarray) -> np.ndarray:
    return (clamp01(a) * 255.0 + 0.5).astype(np.uint8)


def from_u8(a: np.ndarray) -> np.ndarray:
    return a.astype(np.float32) / 255.0


def rgb_to_bgr(a: np.ndarray) -> np.ndarray:
    return a[..., ::-1].copy()


def bgr_to_rgb(a: np.ndarray) -> np.ndarray:
    return a[..., ::-1].copy()


# --------------------------------------------------------------------------- colour adjustments
def adjust_color(rgb: np.ndarray, *, exposure: float = 0.0, contrast: float = 1.0, saturation: float = 1.0,
                 temperature: float = 0.0) -> np.ndarray:
    """Exposure (EV), contrast (around 0.5), saturation and temperature (-1 cool .. +1 warm)."""
    out = rgb.astype(np.float32) * float(2.0 ** exposure)
    if temperature:
        t = float(np.clip(temperature, -1, 1))
        out = out * np.array([1.0 + 0.28 * t, 1.0 + 0.04 * t, 1.0 - 0.28 * t], np.float32)[None, None, :]
    if contrast != 1.0:
        out = (out - 0.5) * float(contrast) + 0.5
    if saturation != 1.0:
        lum = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2])[..., None]
        out = lum + (out - lum) * float(saturation)
    return clamp01(out)


def color_transfer(src_rgb: np.ndarray, ref_rgb: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Reinhard-style colour transfer in CIE Lab (mean/std matching), blended by ``strength``."""
    if strength <= 0:
        return src_rgb
    src_lab = cv2.cvtColor(to_u8(src_rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(to_u8(ref_rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    out = src_lab.copy()
    for c in range(3):
        ms, ss = src_lab[..., c].mean(), src_lab[..., c].std() + 1e-5
        mr, sr = ref_lab[..., c].mean(), ref_lab[..., c].std() + 1e-5
        out[..., c] = (src_lab[..., c] - ms) * (sr / ss) * strength + ms * (1 - strength) + mr * strength
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    return from_u8(cv2.cvtColor(out_u8, cv2.COLOR_LAB2RGB))


# --------------------------------------------------------------------------- alpha compositing
def alpha_composite(dst: np.ndarray, src: np.ndarray, alpha: np.ndarray, mode: str = "normal",
                    opacity: float = 1.0) -> np.ndarray:
    """Composite src (H,W,3) over dst with alpha (H,W) and a blend mode."""
    a = np.clip(alpha.astype(np.float32) * float(opacity), 0.0, 1.0)[..., None]
    s = src.astype(np.float32)
    d = dst.astype(np.float32)
    if mode == "normal":
        blended = s
    elif mode == "multiply":
        blended = d * s
    elif mode == "screen":
        blended = 1.0 - (1.0 - d) * (1.0 - s)
    elif mode == "add":
        blended = np.clip(d + s, 0, 1)
    elif mode == "overlay":
        blended = np.where(d < 0.5, 2 * d * s, 1 - 2 * (1 - d) * (1 - s))
    elif mode == "soft-light":
        blended = (1 - 2 * s) * d * d + 2 * s * d
    else:
        raise ValueError(f"unknown blend mode {mode!r}")
    return clamp01(d * (1 - a) + blended * a)


# --------------------------------------------------------------------------- multiband blending
def _pyr_down(img: np.ndarray) -> np.ndarray:
    return cv2.pyrDown(img)


def _pyr_up(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return cv2.pyrUp(img, dstsize=size)


def laplacian_pyramid_blend(base: np.ndarray, overlay: np.ndarray, mask: np.ndarray,
                            levels: int | None = None) -> np.ndarray:
    """Multiresolution (Laplacian pyramid) blend of overlay onto base using a float mask (0..1)."""
    H, W = base.shape[:2]
    levels = int(levels or max(1, min(6, int(math.log2(max(8, min(H, W)))) - 2)))
    gb, go, gm = [base.astype(np.float32)], [overlay.astype(np.float32)], [mask.astype(np.float32)]
    for _ in range(levels):
        if min(gb[-1].shape[:2]) < 8:
            break
        gb.append(_pyr_down(gb[-1])); go.append(_pyr_down(go[-1])); gm.append(_pyr_down(gm[-1]))
    n = len(gb)
    # Laplacian pyramids: index 0 = finest, n-2 = coarsest band; gb[-1] is the residual
    lb, lo = [], []
    for i in range(n - 1):
        size = (gb[i].shape[1], gb[i].shape[0])
        lb.append(gb[i] - _pyr_up(gb[i + 1], size))
        lo.append(go[i] - _pyr_up(go[i + 1], size))
    out = gb[-1] * (1 - gm[-1][..., None]) + go[-1] * gm[-1][..., None]
    for i in range(n - 2, -1, -1):
        m = gm[i][..., None]
        lap = lb[i] * (1 - m) + lo[i] * m
        out = _pyr_up(out, (gb[i].shape[1], gb[i].shape[0])) + lap
    return clamp01(out)


# --------------------------------------------------------------------------- Poisson seamless clone
def poisson_blend(background: np.ndarray, overlay: np.ndarray, mask: np.ndarray,
                  center: tuple[int, int]) -> tuple[np.ndarray, bool]:
    """Seamless cloning of overlay into background inside mask (uint8 0/255).

    Returns (result_float, used_poisson).  Falls back to the background untouched when the mask is
    empty or the clone fails (e.g. mask touching the border).
    """
    H, W = background.shape[:2]
    m = (mask > 127).astype(np.uint8) * 255
    ys, xs = np.nonzero(m)
    if len(xs) < 16:
        return background, False
    # OpenCV requires the mask to be strictly inside the destination image.
    if xs.min() <= 0 or ys.min() <= 0 or xs.max() >= W - 1 or ys.max() >= H - 1:
        return background, False
    try:
        out = cv2.seamlessClone(to_u8(overlay), to_u8(background), m, (int(center[0]), int(center[1])), cv2.NORMAL_CLONE)
        return from_u8(out), True
    except Exception:  # noqa: BLE001
        return background, False


# --------------------------------------------------------------------------- procedural layers
def gradient_rgb(w: int, h: int, spec: dict[str, Any]) -> np.ndarray:
    """solid / linear / radial gradient → (h,w,3)."""
    xs = (np.arange(w, dtype=np.float32) + 0.5) / w
    ys = (np.arange(h, dtype=np.float32) + 0.5) / h
    xx, yy = np.meshgrid(xs, ys)
    typ = str(spec.get("type", "solid")).lower()

    def stops() -> list[np.ndarray]:
        cols = spec.get("colors") or [[0, 0, 0], [1, 1, 1]]
        return [np.asarray(c, np.float32) / (255.0 if max(c) > 1.5 else 1.0) for c in cols]

    st = stops()
    if typ == "solid":
        return np.broadcast_to(st[0], (h, w, 3)).astype(np.float32).copy()
    if typ == "linear":
        x0, y0 = spec.get("p0", [0, 0]); x1, y1 = spec.get("p1", [1, 1])
        dx, dy = x1 - x0, y1 - y0
        den = dx * dx + dy * dy + 1e-9
        t = np.clip(((xx - x0) * dx + (yy - y0) * dy) / den, 0, 1)
    elif typ == "radial":
        cx, cy = spec.get("center", [0.5, 0.5]); rx, ry = spec.get("radii", [0.7, 0.7])
        t = np.clip(np.sqrt(((xx - cx) / max(rx, 1e-6)) ** 2 + ((yy - cy) / max(ry, 1e-6)) ** 2), 0, 1)
    else:
        raise ValueError(f"unknown gradient type {typ!r}")
    n = len(st)
    if n == 1:
        return np.broadcast_to(st[0], (h, w, 3)).astype(np.float32).copy()
    pos = t * (n - 1)
    i0 = np.minimum(np.floor(pos).astype(np.int32), n - 2)
    f = (pos - i0)[..., None]
    out = np.zeros((h, w, 3), np.float32)
    for k in range(n - 1):
        m = i0 == k
        out[m] = st[k] * (1 - f[m]) + st[k + 1] * f[m]
    return out


def haze(rgb: np.ndarray, color, strength: float, *, top: float = 0.0, bottom: float = 1.0) -> np.ndarray:
    """Atmospheric haze: vertical blend toward a colour (stronger where weight is high)."""
    h, w = rgb.shape[:2]
    c = np.asarray(color, np.float32) / (255.0 if max(color) > 1.5 else 1.0)
    ys = (np.arange(h, dtype=np.float32) + 0.5) / h
    wgt = np.clip((ys - top) / max(1e-6, bottom - top), 0, 1)
    a = (wgt * float(strength))[:, None, None]
    return clamp01(rgb * (1 - a) + c[None, None, :] * a)


def additive_glow(rgb: np.ndarray, center, radii, color, strength: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    xs = (np.arange(w, dtype=np.float32) + 0.5) / w
    ys = (np.arange(h, dtype=np.float32) + 0.5) / h
    xx, yy = np.meshgrid(xs, ys)
    d2 = ((xx - center[0]) / max(radii[0], 1e-5)) ** 2 + ((yy - center[1]) / max(radii[1], 1e-5)) ** 2
    g = np.exp(-d2 * 2.2) * float(strength)
    c = np.asarray(color, np.float32) / (255.0 if max(color) > 1.5 else 1.0)
    return clamp01(rgb + g[..., None] * c[None, None, :])


def soft_shadow(rgb: np.ndarray, center, radii, strength: float = 0.5) -> np.ndarray:
    h, w = rgb.shape[:2]
    xs = (np.arange(w, dtype=np.float32) + 0.5) / w
    ys = (np.arange(h, dtype=np.float32) + 0.5) / h
    xx, yy = np.meshgrid(xs, ys)
    d2 = ((xx - center[0]) / max(radii[0], 1e-5)) ** 2 + ((yy - center[1]) / max(radii[1], 1e-5)) ** 2
    s = 1.0 - np.clip(float(strength) * np.exp(-d2 * 1.8), 0, 0.95)
    return clamp01(rgb * s[..., None])


def water_band(rgb: np.ndarray, *, horizon_y: float, sun_x: float = 0.5, deep=(0.02, 0.06, 0.10),
               shallow=(0.06, 0.16, 0.18), glitter=0.5, ripple=0.5, seed: float = 1.0,
               foam: float = 0.0) -> np.ndarray:
    """Procedural water surface below ``horizon_y`` (normalised), with perspective ripples + sun glitter."""
    h, w = rgb.shape[:2]
    y0 = int(np.clip(horizon_y, 0.0, 1.0) * h)
    if y0 >= h - 1:
        return rgb
    out = rgb.copy()
    xs = (np.arange(w, dtype=np.float32) + 0.5) / w
    ys = (np.arange(h - y0, dtype=np.float32) + 0.5) / (h - y0)
    xx, yy = np.meshgrid(xs, ys)
    # perspective: ripples shrink toward the horizon
    persp = (yy + 0.08) ** 1.6
    phase = (xx * 34.0 + seed * 3.1) + yy * 6.0
    ripple_v = np.sin(phase * 2.2) * 0.5 + np.sin(phase * 5.1 + 1.7) * 0.25 + np.sin(xx * 90.0 + yy * 20.0) * 0.15
    ripple_v = ripple_v * float(ripple)
    d = np.asarray(deep, np.float32); s = np.asarray(shallow, np.float32)
    base = d[None, None, :] * (1 - yy[..., None] * 0.6) + s[None, None, :] * (yy[..., None] * 0.6)
    base = base * (1.0 + 0.28 * ripple_v[..., None] * persp[..., None])
    # sun glitter column
    if glitter > 0:
        colw = 0.035 + 0.10 * yy
        gx = np.exp(-((xx - sun_x) / colw) ** 2)
        spark = np.clip(np.sin(xx * 140.0 + yy * 50.0 + seed) * np.sin(yy * 60.0 + xx * 20.0), 0, 1) ** 6
        gl = (gx * (0.35 + spark) * float(glitter) * (0.35 + 0.65 * yy))[..., None]
        base = base + gl * np.array([1.0, 0.72, 0.38], np.float32)[None, None, :]
    if foam > 0:
        fn = np.clip(np.sin(xx * 60.0 + seed) * np.sin(yy * 14.0 + xx * 9.0), 0, 1) ** 4
        base = base + (fn * float(foam) * (0.3 + 0.7 * yy))[..., None] * np.array([0.9, 0.95, 1.0], np.float32)
    # soft seam at the horizon: blend the top rows of the band
    band = clamp01(base)
    out[y0:] = band
    return out


def reflection_layer(src_rgb: np.ndarray, src_alpha: np.ndarray, canvas_w: int, canvas_h: int, *, horizon_y: float,
                     center_x: float, opacity: float = 0.45, stretch: float = 0.85, blur: float = 1.5,
                     tint=(0.85, 0.95, 1.0)) -> tuple[np.ndarray, np.ndarray]:
    """Build a flipped, softened mirror copy of a layer below the horizon (returns rgb, alpha on canvas)."""
    h, w = src_rgb.shape[:2]
    if h < 2:
        return np.zeros((canvas_h, canvas_w, 3), np.float32), np.zeros((canvas_h, canvas_w), np.float32)
    # take the bottom part of the source (closest to the water), flip it
    part_h = min(h, int(h * 0.65))
    part = src_rgb[h - part_h:][::-1]
    part_a = src_alpha[h - part_h:][::-1]
    new_h = max(1, int(part_h * stretch))
    part = cv2.resize(part, (w, new_h), interpolation=cv2.INTER_LINEAR)
    part_a = cv2.resize(part_a, (w, new_h), interpolation=cv2.INTER_LINEAR)
    if blur > 0:
        part = cv2.GaussianBlur(part, (0, 0), blur)
        part_a = cv2.GaussianBlur(part_a, (0, 0), blur)
    # vertical fade with distance from horizon
    fade = np.linspace(1.0, 0.15, new_h, dtype=np.float32)[:, None]
    part_a = part_a * fade * float(opacity)
    rgb = np.zeros((canvas_h, canvas_w, 3), np.float32)
    alpha = np.zeros((canvas_h, canvas_w), np.float32)
    y0 = int(np.clip(horizon_y * canvas_h, 0, canvas_h))
    x0 = int(round(center_x * canvas_w - w / 2))
    y1 = min(canvas_h, y0 + new_h)
    xa = max(0, x0); xb = min(canvas_w, x0 + w)
    if y1 <= y0 or xb <= xa:
        return rgb, alpha
    sx0 = xa - x0; sx1 = sx0 + (xb - xa)
    rgb[y0:y1, xa:xb] = part[: y1 - y0, sx0:sx1] * np.asarray(tint, np.float32)[None, None, :]
    alpha[y0:y1, xa:xb] = part_a[: y1 - y0, sx0:sx1]
    return rgb, alpha


def vignette(rgb: np.ndarray, amount: float, inner: float = 0.5, outer: float = 1.08) -> np.ndarray:
    h, w = rgb.shape[:2]
    xs = (np.arange(w, dtype=np.float32) + 0.5) / w
    ys = (np.arange(h, dtype=np.float32) + 0.5) / h
    xx, yy = np.meshgrid(xs, ys)
    d = np.sqrt(((xx - 0.5) * 2) ** 2 + ((yy - 0.5) * 2) ** 2) / math.sqrt(2.0)
    t = np.clip((d - inner) / max(1e-6, outer - inner), 0, 1)
    t = t * t * (3 - 2 * t)
    return clamp01(rgb * (1.0 - float(amount) * t)[..., None])


def grain(rgb: np.ndarray, amount: float, seed: int = 0) -> np.ndarray:
    if amount <= 0:
        return rgb
    rng = np.random.default_rng(int(seed))
    n = rng.normal(0.0, float(amount), rgb.shape[:2] + (1,)).astype(np.float32)
    return clamp01(rgb + n)
