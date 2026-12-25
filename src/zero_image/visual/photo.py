"""Camera/photo pipeline for the field renderer.

Post-process pass applied after the field shading: filmic tonemap, photographic
fill, chromatic aberration, lens flare, local micro-contrast, sensor grain,
optical vignette.  This is what separates "rendered CG" from "photograph".

Training-free, CPU-only, no reference images.
"""
from __future__ import annotations

import numpy as np

__all__ = ["apply_camera_pass", "aces_filmic", "fiber_flow_field"]


def _s2l(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _l2s(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1.0 / 2.4) - 0.055)


def aces_filmic(x: np.ndarray) -> np.ndarray:
    """Narkowicz ACES approximation, applied on linear values."""
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    y = (x * (a * x + b)) / (x * (c * x + d) + e)
    return np.clip(y, 0.0, 1.0).astype(np.float32)


def _blur1d(img: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return img
    k = np.hanning(2 * r + 1).astype(np.float32)
    k /= k.sum()
    out = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 0, img)
    out = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 1, out)
    return out.astype(np.float32)


def apply_camera_pass(img_lin: np.ndarray, cfg: dict | None = None, seed: int = 0,
                      depth: np.ndarray | None = None) -> np.ndarray:
    """img_lin: HxWx3 linear [0..~4] array (renderer output before display encode).
    depth: optional HxW normalised scene depth (0 near .. 1 far) for depth-of-field.

    Returns the final sRGB-encoded array ready for uint8 conversion.
    """
    cfg = cfg or {}
    img = np.clip(img_lin, 0.0, 8.0).astype(np.float32)
    rng = np.random.default_rng(seed)
    H, W = img.shape[:2]

    # ---- 0. depth of field from the scene z-buffer (variable CoC, single blur level)
    dof_k = float(cfg.get("dof", 0.0))
    if dof_k > 0 and depth is not None and depth.shape[:2] == (H, W):
        focus = float(cfg.get("focus", 0.5))
        coc = np.clip(np.abs(depth - focus) * dof_k, 0.0, 1.0).astype(np.float32)
        r_dof = max(2, min(H, W) // 30)
        blurred = _blur1d(img, r_dof)
        img = img * (1.0 - coc[..., None]) + blurred * coc[..., None]

    # ---- 0b. light bleed (cheap GI): blurred colour added back into shadowed areas
    bleed = float(cfg.get("bleed", 0.12))
    if bleed > 0:
        r_b = max(6, min(H, W) // 12)
        low = _blur1d(img, r_b)
        lum0 = img.mean(2, keepdims=True)
        wsh = np.clip(1.0 - lum0 * 2.0, 0.0, 1.0)
        img = img + bleed * low * wsh

    # ---- 1. filmic tonemap (ACES) instead of linear soft shoulder
    img = aces_filmic(img)

    # ---- 2. photographic fill: lift shadows with scene-average tint (fake GI)
    fill = float(cfg.get("fill", 0.10))
    if fill > 0:
        avg = img.reshape(-1, 3).mean(0)
        lum = img.mean(2, keepdims=True)
        shadow_w = np.clip(1.0 - lum * 2.2, 0.0, 1.0) ** 1.5
        img = img + fill * shadow_w * avg[None, None, :] * 1.4

    # ---- 3. local micro-contrast (large-radius unsharp, luminance only)
    mc = float(cfg.get("micro_contrast", 0.55))
    if mc > 0:
        r = max(6, min(W, H) // 40)
        low = _blur1d(img, r)
        img = np.clip(img + mc * (img - low), 0.0, 1.6)

    # ---- 4. chromatic aberration (radial channel shift)
    ca = float(cfg.get("chromatic_aberration", 0.0016))
    if ca > 0:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        cx, cy = (W - 1) / 2, (H - 1) / 2
        dx, dy = (xx - cx) / cx, (yy - cy) / cy
        rr = (dx * dx + dy * dy)[..., None]
        shift = ca * rr * np.array([[[1.0, 0.55, 0.0]]], np.float32)  # R shifts out, B in
        out = np.empty_like(img)
        for ch, s in enumerate([1.0, 0.55, 0.0]):
            sh = shift[..., 0] * (1.0 if ch == 0 else (-1.0 if ch == 2 else 0.35))
            sx = np.clip((xx + sh * dx * cx).astype(np.int32), 0, W - 1)
            sy = np.clip((yy + sh * dy * cy).astype(np.int32), 0, H - 1)
            out[..., ch] = img[sy, sx, ch]
        img = out

    # ---- 5. lens flare / glare: soft bloom re-added from bright areas
    fl = float(cfg.get("flare", 0.10))
    if fl > 0:
        lum = img.mean(2)
        bright = np.clip(lum - 0.72, 0.0, 1.0) ** 2
        glare = _blur1d(bright, max(8, min(W, H) // 22))[..., None]
        tint = np.array([1.0, 0.92, 0.80], np.float32)
        img = np.clip(img + fl * glare * tint[None, None, :], 0.0, 1.5)

    # ---- 6. optical vignette cos^4
    vy = float(cfg.get("vignette", 0.28))
    if vy > 0:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        dxn, dyn = (xx - W / 2) / W, (yy - H / 2) / H
        rr = np.sqrt(dxn * dxn + dyn * dyn)
        cos4 = np.clip(1.0 / (1.0 + 3.0 * rr * rr), 0.0, 1.0) ** 4
        vig = 1.0 - vy * (1.0 - cos4)
        img = img * vig[..., None]

    # ---- 7. sensor grain (per-pixel luminance noise + chroma noise)
    g = float(cfg.get("grain", 0.020))
    if g > 0:
        lum_noise = rng.normal(0, g, (H, W, 1)).astype(np.float32)
        chroma_noise = rng.normal(0, g * 0.45, (H, W, 3)).astype(np.float32)
        chroma_noise = chroma_noise - chroma_noise.mean(2, keepdims=True)
        # grain stronger in shadows (real sensors)
        lum = img.mean(2, keepdims=True)
        wgt = 0.6 + 0.8 * np.clip(1.0 - lum * 1.6, 0.0, 1.0)
        img = img + (lum_noise + chroma_noise) * wgt

    return _l2s(np.clip(img, 0.0, 1.0))


def fiber_flow_field(H: int, W: int, flow: np.ndarray, rng: np.random.Generator,
                     strands: int = 9000, length_px: int = 14, width_px: int = 1,
                     strength: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Anisotropic fiber overlay (Kajiya-Kay inspired, 2D).

    flow: HxWx2 unit vectors giving local fiber direction (e.g. radial from a
    center, or downward for hair).  Returns (overlay_rgb, alpha) to composite.
    """
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    canvas = np.zeros((H, W, 3), np.float32)
    alpha = np.zeros((H, W), np.float32)
    for _ in range(strands):
        x0 = float(rng.uniform(0, W - 1)); y0 = float(rng.uniform(0, H - 1))
        fx, fy = flow[min(int(y0), H - 1), min(int(x0), W - 1)]
        ang = float(rng.normal(0, 0.25))
        ca, sa = np.cos(ang), np.sin(ang)
        dx, dy = fx * ca - fy * sa, fx * sa + fy * ca
        L = int(max(3, length_px * rng.uniform(0.6, 1.4)))
        shade = float(rng.uniform(0.55, 1.0))
        col = np.array([shade, shade * 0.97, shade * 0.93], np.float32)
        px, py = x0, y0
        for _ in range(L):
            xi, yi = int(px), int(py)
            if 0 <= xi < W and 0 <= yi < H:
                a = width_px * 0.5
                alpha[yi, xi] = max(alpha[yi, xi], 0.75)
                if a >= 1:
                    for ox in range(-int(a), int(a) + 1):
                        xj = min(max(xi + ox, 0), W - 1)
                        alpha[yi, xj] = max(alpha[yi, xj], 0.75 - 0.35 * abs(ox) / a)
                        canvas[yi, xj] = col
                else:
                    canvas[yi, xi] = col
            # follow the flow field
            fx2, fy2 = flow[min(max(int(py), 0), H - 1), min(max(int(px), 0), W - 1)]
            fx, fy = 0.7 * fx + 0.3 * fx2, 0.7 * fy + 0.3 * fy2
            n = np.hypot(fx, fy) or 1.0
            px += fx / n; py += fy / n
    return canvas, alpha * strength


def fiber_layer(win_h: int, win_w: int, flow: np.ndarray, mask: np.ndarray, rng: np.random.Generator,
                density: float = 1.0, length: int = 14, width: float = 1.0,
                tint: tuple = (1.0, 1.0, 1.0), sheen: float = 0.5,
                base_lum: np.ndarray | None = None, light_dir: tuple = (-0.5, -0.5)) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised anisotropic fiber/fur/grass layer for one shape window.

    flow: (h, w, 2) unit vectors (local fiber direction).
    mask: (h, w) coverage 0..1 of the shape.
    base_lum: (h, w) luminance of the shaded base image (linear), so strands
              inherit the local lighting instead of being flat-coloured.
    light_dir: screen-space (dx, dy) of the key light for a Kajiya-Kay-like sheen.
    Returns (strand_rgb, alpha) in linear space, same shape as the window.
    """
    area = float(win_h * win_w)
    n = int(max(0, density) * area / 26.0)
    if n < 8:
        return np.zeros((win_h, win_w, 3), np.float32), np.zeros((win_h, win_w), np.float32)
    n = min(n, 400000)
    ys = rng.integers(0, win_h, n)
    xs = rng.integers(0, win_w, n)
    keep = mask[ys, xs] > 0.2
    ys, xs = ys[keep], xs[keep]
    if ys.size < 4:
        return np.zeros((win_h, win_w, 3), np.float32), np.zeros((win_h, win_w), np.float32)
    fx = flow[ys, xs, 0].astype(np.float32)
    fy = flow[ys, xs, 1].astype(np.float32)
    ang = rng.normal(0.0, 0.28, ys.size).astype(np.float32)
    ca, sa = np.cos(ang), np.sin(ang)
    dx = fx * ca - fy * sa
    dy = fx * sa + fy * ca
    shade = rng.uniform(0.55, 1.0, ys.size).astype(np.float32)
    # Kajiya-Kay-like sheen: strands aligned with the light brighten
    ld = np.array(light_dir, np.float32)
    ld = ld / (np.linalg.norm(ld) + 1e-6)
    align = np.abs(dx * ld[0] + dy * ld[1])
    spec = 1.0 + sheen * (align ** 4) * 1.8
    lum0 = np.ones(ys.size, np.float32) if base_lum is None else base_lum[ys, xs]
    col = np.stack([shade * tint[0], shade * tint[1], shade * tint[2]], axis=1) * (spec * (0.30 + 1.1 * lum0))[:, None]
    py = ys.astype(np.float32)
    px = xs.astype(np.float32)
    acc = np.zeros((win_h, win_w, 3), np.float32)
    cnt = np.zeros((win_h, win_w), np.float32)
    L = int(max(2, min(64, length)))
    for _ in range(L):
        iy = np.clip(py.astype(np.int32), 0, win_h - 1)
        ix = np.clip(px.astype(np.int32), 0, win_w - 1)
        np.add.at(acc, (iy, ix), col)
        np.add.at(cnt, (iy, ix), 1.0)
        if width > 1.0:
            for ox in (-1, 1):
                ix2 = np.clip(ix + ox, 0, win_w - 1)
                np.add.at(acc, (iy, ix2), col * 0.55)
                np.add.at(cnt, (iy, ix2), 0.55)
        nfx = flow[iy, ix, 0]
        nfy = flow[iy, ix, 1]
        fx = 0.72 * fx + 0.28 * nfx
        fy = 0.72 * fy + 0.28 * nfy
        nrm = np.sqrt(fx * fx + fy * fy) + 1e-6
        px = px + fx / nrm
        py = py + fy / nrm
    covered = cnt > 0
    rgb = np.zeros((win_h, win_w, 3), np.float32)
    rgb[covered] = acc[covered] / cnt[covered][:, None]
    alpha = (1.0 - np.exp(-cnt * 0.85)) * mask
    return rgb, alpha.astype(np.float32)
