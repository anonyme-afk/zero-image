"""Visual analysis of a reference image (machine-readable, no pretrained generative model).

Uses classical computer vision (OpenCV + numpy):
* foreground / background mask (GrabCut with a centre prior, saliency fallback),
* dominant colours (k-means), luminance / contrast / saturation statistics,
* edge density, sharpness (Laplacian variance), high-frequency texture energy, entropy,
* horizon estimate (strongest row-wise luminance gradient),
* lighting direction hint (luminance centroid relative to the image centre),
* heuristic depth hint (vertical prior + luminance; NOT a learned depth model),
* perspective hint (Hough line count; vanishing point not estimated).

All outputs are JSON-serialisable; the foreground mask can be saved as a PNG next to the asset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ANALYSIS_MAX_SIDE = 256


def load_rgb(path_or_image) -> np.ndarray:
    """Return float32 RGB in [0,1], shape (H,W,3)."""
    if isinstance(path_or_image, (str, Path)):
        img = Image.open(path_or_image).convert("RGB")
        return np.asarray(img, dtype=np.float32) / 255.0
    if isinstance(path_or_image, Image.Image):
        return np.asarray(path_or_image.convert("RGB"), dtype=np.float32) / 255.0
    arr = np.asarray(path_or_image)
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, -1)
    return np.clip(arr[..., :3].astype(np.float32), 0.0, 1.0)


def _foreground_mask(rgb: np.ndarray) -> tuple[np.ndarray, str]:
    """GrabCut with centre rectangle; saliency fallback if the result is degenerate."""
    h, w = rgb.shape[:2]
    bgr = (np.clip(rgb[..., ::-1], 0, 1) * 255).astype(np.uint8)
    mask = np.zeros((h, w), np.uint8)
    try:
        rect = (int(w * 0.08), int(h * 0.06), int(w * 0.84), int(h * 0.88))
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        cv2.grabCut(bgr, mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
        fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        cov = float((fg > 0).mean())
        if 0.04 <= cov <= 0.92:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)
            return fg, "grabcut"
    except Exception:  # noqa: BLE001
        pass
    # saliency fallback: colour distance from the border mean + centre prior
    border = np.concatenate([rgb[: max(1, h // 20)].reshape(-1, 3), rgb[-max(1, h // 20):].reshape(-1, 3),
                             rgb[:, : max(1, w // 20)].reshape(-1, 3), rgb[:, -max(1, w // 20):].reshape(-1, 3)])
    bg_mean = border.mean(0)
    dist = np.linalg.norm(rgb - bg_mean[None, None, :], axis=-1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    prior = np.exp(-(((xx / w - 0.5) / 0.42) ** 2 + ((yy / h - 0.5) / 0.45) ** 2))
    score = dist * (0.5 + 0.5 * prior)
    score = cv2.GaussianBlur(score.astype(np.float32), (0, 0), 1.5)
    thr = float(np.percentile(score, 70))
    fg = np.where(score > max(thr, 0.08), 255, 0).astype(np.uint8)
    return fg, "saliency"


def analyze_image(source, *, save_mask_path: str | Path | None = None) -> dict[str, Any]:
    """Analyse a reference image; returns a JSON-serialisable dict (+ optional mask PNG)."""
    rgb_full = load_rgb(source)
    H0, W0 = rgb_full.shape[:2]
    scale = min(1.0, ANALYSIS_MAX_SIDE / max(H0, W0))
    if scale < 1.0:
        W, H = int(round(W0 * scale)), int(round(H0 * scale))
        rgb = cv2.resize(rgb_full, (W, H), interpolation=cv2.INTER_AREA)
    else:
        W, H, rgb = W0, H0, rgb_full
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    gray = (lum * 255).astype(np.uint8)

    # ---- basic statistics
    mean_rgb = rgb.reshape(-1, 3).mean(0)
    p5, p95 = np.percentile(lum, [5, 95])
    sat = (rgb.max(-1) - rgb.min(-1))
    stats = {"mean_luminance": round(float(lum.mean()), 4), "std_luminance": round(float(lum.std()), 4),
             "contrast_p95_p5": round(float(p95 - p5), 4), "mean_saturation": round(float(sat.mean()), 4),
             "mean_rgb": [round(float(v), 4) for v in mean_rgb]}

    # ---- dominant colours (k-means on subsample)
    pix = rgb.reshape(-1, 3)
    rng = np.random.default_rng(0)
    sub = pix[rng.choice(pix.shape[0], size=min(4000, pix.shape[0]), replace=False)].astype(np.float32)
    k = 5
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(sub, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.ravel(), minlength=k)
    order = np.argsort(-counts)
    dominant = [{"rgb": [int(round(float(c) * 255)) for c in centers[i]], "share": round(float(counts[i] / counts.sum()), 3)}
                for i in order]

    # ---- edges / sharpness / texture / entropy
    edges = cv2.Canny(gray, 60, 160)
    edge_density = float((edges > 0).mean())
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    gx = np.abs(np.diff(lum, axis=1)).mean()
    gy = np.abs(np.diff(lum, axis=0)).mean()
    hist = np.histogram(gray, bins=32, range=(0, 256))[0].astype(np.float64)
    p = hist / max(1.0, hist.sum())
    entropy = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    texture = {"edge_density": round(edge_density, 4), "sharpness_laplacian_var": round(lap_var, 2),
               "high_freq_energy": round(float(gx + gy), 4), "entropy_bits": round(entropy, 3)}

    # ---- horizon estimate (strongest vertical luminance gradient row)
    row_prof = np.abs(np.diff(lum, axis=0)).mean(axis=1)
    row_s = cv2.GaussianBlur(row_prof.reshape(-1, 1).astype(np.float32), (1, 0), sigmaX=0, sigmaY=3).ravel()
    lo, hi = int(H * 0.15), int(H * 0.85)
    band = row_s[lo:hi]
    hy = int(lo + int(np.argmax(band)))
    horizon = {"y": round(hy / H, 4), "confidence": round(float(band.max() / (band.mean() + 1e-6)), 2)}

    # ---- lighting direction hint (bright centroid relative to centre)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    wgt = np.clip(lum - lum.mean(), 0, None)
    tot = float(wgt.sum()) + 1e-6
    cx = float((xs * wgt).sum() / tot) / W
    cy = float((ys * wgt).sum() / tot) / H
    lighting = {"bright_centroid": [round(cx, 3), round(cy, 3)],
                "light_from": [round(0.5 - cx, 3), round(0.5 - cy, 3)],
                "top_bottom_luminance": [round(float(lum[: H // 2].mean()), 3), round(float(lum[H // 2:].mean()), 3)]}

    # ---- foreground mask
    fg, method = _foreground_mask(rgb)
    ys2, xs2 = np.nonzero(fg > 0)
    cov = float((fg > 0).mean())
    if len(xs2):
        bbox = [int(xs2.min()), int(ys2.min()), int(xs2.max()), int(ys2.max())]
        bbox_n = [round(bbox[0] / W, 3), round(bbox[1] / H, 3), round(bbox[2] / W, 3), round(bbox[3] / H, 3)]
    else:
        bbox = bbox_n = None
    mask_info = {"method": method, "coverage": round(cov, 4), "bbox": bbox, "bbox_normalized": bbox_n}

    # ---- heuristic depth hint (NOT a learned depth model)
    depth = 0.5 + 0.35 * (ys / max(1, H - 1) - 0.5) + 0.25 * (lum - lum.mean())
    depth = np.clip(depth, 0, 1)
    depth_hint = {"kind": "heuristic (vertical prior + luminance)", "top_mean": round(float(depth[: H // 2].mean()), 3),
                  "bottom_mean": round(float(depth[H // 2:].mean()), 3)}

    # ---- perspective hint
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=60, minLineLength=max(20, W // 8), maxLineGap=6)
    n_lines = 0 if lines is None else int(len(lines))
    perspective = {"hough_lines": n_lines, "vanishing_point": None,
                   "note": "vanishing point not estimated (classical Hough line count only)"}

    out = {"width": int(W0), "height": int(H0), "analysis_size": [int(W), int(H)], "stats": stats,
           "dominant_colors": dominant, "texture": texture, "horizon": horizon, "lighting": lighting,
           "mask": mask_info, "depth_hint": depth_hint, "perspective": perspective}
    if save_mask_path is not None:
        p = Path(save_mask_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(fg, mode="L").save(p)
        out["mask_path"] = str(p.resolve())
    return out


def foreground_mask(source, *, max_side: int | None = None) -> np.ndarray:
    """Return a uint8 foreground mask (0/255) at the source's original size."""
    rgb = load_rgb(source)
    H, W = rgb.shape[:2]
    small = rgb
    if max_side and max(H, W) > max_side:
        s = max_side / max(H, W)
        small = cv2.resize(rgb, (max(8, int(W * s)), max(8, int(H * s))), interpolation=cv2.INTER_AREA)
    m, _ = _foreground_mask(small)
    if m.shape != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
    return m
