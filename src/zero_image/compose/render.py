"""Raster target renderer for compositions: layers → transforms → masks → harmonisation → fusion.

The result is a genuine raster target (PNG) built from real reference photographs + procedural
completion, ready to be learned by the gradient-descent Gaussian blob painter.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from PIL import Image

from zero_image.compose import fusion as F
from zero_image.references.analyze import foreground_mask, load_rgb


def _rotate_expand(rgb: np.ndarray, alpha: np.ndarray, deg: float) -> tuple[np.ndarray, np.ndarray]:
    if abs(deg) < 1e-3:
        return rgb, alpha
    h, w = rgb.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), deg, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw = int(math.ceil(h * sin + w * cos)); nh = int(math.ceil(h * cos + w * sin))
    M[0, 2] += nw / 2.0 - cx
    M[1, 2] += nh / 2.0 - cy
    rgb_r = cv2.warpAffine(rgb, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    a_r = cv2.warpAffine(alpha, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return rgb_r, a_r


def _layer_mask(rgb: np.ndarray, spec: Any) -> tuple[np.ndarray, str]:
    h, w = rgb.shape[:2]
    if spec == "none":
        return np.ones((h, w), np.float32), "none"
    if spec == "auto":
        m = foreground_mask(rgb, max_side=256)
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        k = max(1, int(round(min(h, w) * 0.006)))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker)
        m = cv2.GaussianBlur(m, (0, 0), max(0.6, min(h, w) * 0.004))
        return np.clip(m, 0, 1), "auto"
    if isinstance(spec, dict) and spec.get("type") == "rect":
        x0, y0, x1, y1 = spec["box"]
        m = np.zeros((h, w), np.float32)
        m[int(y0 * h):max(int(y0 * h) + 1, int(y1 * h)), int(x0 * w):max(int(x0 * w) + 1, int(x1 * w))] = 1.0
        m = cv2.GaussianBlur(m, (0, 0), max(0.6, min(h, w) * 0.004))
        return m, "rect"
    return np.ones((h, w), np.float32), "none"


def _paste(canvas_w: int, canvas_h: int, rgb: np.ndarray, alpha: np.ndarray, cx: float, cy: float):
    h, w = rgb.shape[:2]
    out_rgb = np.zeros((canvas_h, canvas_w, 3), np.float32)
    out_a = np.zeros((canvas_h, canvas_w), np.float32)
    x0 = int(round(cx - w / 2.0)); y0 = int(round(cy - h / 2.0))
    xa, xb = max(0, x0), min(canvas_w, x0 + w)
    ya, yb = max(0, y0), min(canvas_h, y0 + h)
    if xb <= xa or yb <= ya:
        return out_rgb, out_a, [0, 0, 0, 0]
    out_rgb[ya:yb, xa:xb] = rgb[ya - y0:yb - y0, xa - x0:xb - x0]
    out_a[ya:yb, xa:xb] = alpha[ya - y0:yb - y0, xa - x0:xb - x0]
    return out_rgb, out_a, [int(xa), int(ya), int(xb), int(yb)]


def _colorfulness(rgb: np.ndarray) -> float:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg = r - g; yb = 0.5 * (r + g) - b
    return float(math.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * math.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def render_composition(comp: dict[str, Any], ref_store) -> tuple[Image.Image, dict[str, Any]]:
    """Render a composition document to a raster target image + diagnostics."""
    W, H = int(comp["width"]), int(comp["height"])
    bg = comp.get("background") or {"type": "solid", "color": [0.06, 0.06, 0.08]}
    btype = str(bg.get("type", "solid")).lower()
    if btype == "asset":
        rec = ref_store.get(bg["asset_id"])
        src = load_rgb(rec.path)
        sh, sw = src.shape[:2]
        s = max(W / sw, H / sh)
        r = cv2.resize(src, (max(1, int(sw * s)), max(1, int(sh * s))), interpolation=cv2.INTER_AREA)
        y0 = (r.shape[0] - H) // 2; x0 = (r.shape[1] - W) // 2
        canvas = r[y0:y0 + H, x0:x0 + W].copy()
    else:
        canvas = F.gradient_rgb(W, H, bg)

    layers = sorted(enumerate(comp.get("layers") or []), key=lambda t: (t[1].get("z", 0.0), t[0]))
    rendered: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    layer_diag: list[dict[str, Any]] = []

    for _, layer in layers:
        rec = ref_store.get(layer["asset_id"])
        rgb = load_rgb(rec.path)
        if layer.get("crop"):
            x0, y0, x1, y1 = layer["crop"]
            hh, ww = rgb.shape[:2]
            rgb = rgb[int(y0 * hh):max(int(y0 * hh) + 1, int(y1 * hh)), int(x0 * ww):max(int(x0 * ww) + 1, int(x1 * ww))]
        if layer.get("flip_x"):
            rgb = rgb[:, ::-1].copy()
        alpha, mask_kind = _layer_mask(rgb, layer.get("mask", "auto"))
        tw = max(2, int(round(float(layer["scale"]) * W)))
        th = max(2, int(round(tw * rgb.shape[0] / rgb.shape[1])))
        rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA if tw < rgb.shape[1] else cv2.INTER_CUBIC)
        alpha = cv2.resize(alpha, (tw, th), interpolation=cv2.INTER_LINEAR)
        rgb, alpha = _rotate_expand(rgb, alpha, float(layer.get("rotation", 0.0)))
        rgb = F.adjust_color(rgb, **layer.get("adjust", {}))
        feather = float(layer.get("feather", 0.0))
        if feather > 0:
            alpha = cv2.GaussianBlur(alpha, (0, 0), max(0.8, feather * min(W, H) * 0.35))
        lrgb, la, bbox = _paste(W, H, rgb, alpha, float(layer["position"][0]) * W, float(layer["position"][1]) * H)
        rendered[layer["id"]] = (lrgb, la)
        blend = layer.get("blend", "normal")
        opacity = float(layer.get("opacity", 1.0))
        used = blend
        if blend == "seamless":
            m255 = (np.clip(la * opacity, 0, 1) * 255).astype(np.uint8)
            ys, xs = np.nonzero(m255 > 127)
            if len(xs) > 32:
                center = (int(xs.mean()), int(ys.mean()))
                res, ok = F.poisson_blend(canvas, lrgb, m255, center)
                if ok:
                    canvas = res
                else:
                    canvas = F.alpha_composite(canvas, lrgb, la, "normal", opacity); used = "normal(fallback)"
            else:
                canvas = F.alpha_composite(canvas, lrgb, la, "normal", opacity); used = "normal(fallback)"
        elif blend == "multiband":
            canvas = F.laplacian_pyramid_blend(canvas, lrgb, np.clip(la * opacity, 0, 1))
        else:
            canvas = F.alpha_composite(canvas, lrgb, la, blend, opacity)
        cov = float((la > 0.05).mean())
        lum_l = 0.2126 * lrgb[..., 0] + 0.7152 * lrgb[..., 1] + 0.0722 * lrgb[..., 2]
        layer_diag.append({"id": layer["id"], "asset_id": layer["asset_id"], "role": layer.get("role", "general"),
                           "mask": mask_kind, "blend_used": used, "coverage": round(cov, 4), "bbox": bbox,
                           "mean_luminance": round(float(lum_l[la > 0.05].mean()) if cov > 0 else 0.0, 3)})

    # ------------------------------------------------------------- procedural completion / harmonisation
    proc_diag: list[dict[str, Any]] = []
    for step in comp.get("procedural") or []:
        typ = str(step.get("type", "")).lower()
        if typ == "water":
            canvas = F.water_band(canvas, horizon_y=float(step.get("horizon_y", 0.55)),
                                  sun_x=float(step.get("sun_x", 0.5)), deep=tuple(step.get("deep", (0.02, 0.06, 0.10))),
                                  shallow=tuple(step.get("shallow", (0.06, 0.16, 0.18))),
                                  glitter=float(step.get("glitter", 0.5)), ripple=float(step.get("ripple", 0.5)),
                                  seed=float(step.get("seed", 1.0)), foam=float(step.get("foam", 0.0)))
        elif typ == "haze":
            canvas = F.haze(canvas, step.get("color", [1.0, 0.6, 0.35]), float(step.get("strength", 0.3)),
                            top=float(step.get("top", 0.0)), bottom=float(step.get("bottom", 1.0)))
        elif typ == "glow":
            canvas = F.additive_glow(canvas, step.get("center", [0.5, 0.4]), step.get("radii", [0.25, 0.25]),
                                     step.get("color", [1.0, 0.7, 0.4]), float(step.get("strength", 0.4)))
        elif typ == "shadow":
            canvas = F.soft_shadow(canvas, step.get("center", [0.5, 0.8]), step.get("radii", [0.3, 0.08]),
                                   float(step.get("strength", 0.5)))
        elif typ == "reflection":
            src = rendered.get(step.get("layer"))
            if src is not None:
                rl, ra = F.reflection_layer(src[0], src[1], W, H, horizon_y=float(step.get("horizon_y", 0.55)),
                                            center_x=float(step.get("center_x", 0.5)), opacity=float(step.get("opacity", 0.45)),
                                            stretch=float(step.get("stretch", 0.85)), blur=float(step.get("blur", 1.5)),
                                            tint=tuple(step.get("tint", (0.85, 0.95, 1.0))))
                canvas = F.alpha_composite(canvas, rl, ra, "normal", 1.0)
        elif typ == "vignette":
            canvas = F.vignette(canvas, float(step.get("amount", 0.3)), float(step.get("inner", 0.5)),
                                float(step.get("outer", 1.08)))
        elif typ == "grain":
            canvas = F.grain(canvas, float(step.get("amount", 0.01)), int(step.get("seed", 0)))
        elif typ == "grade":
            canvas = F.adjust_color(canvas, exposure=float(step.get("exposure", 0.0)), contrast=float(step.get("contrast", 1.0)),
                                    saturation=float(step.get("saturation", 1.0)), temperature=float(step.get("temperature", 0.0)))
        proc_diag.append({"type": typ})

    canvas = F.clamp01(canvas)
    lum = 0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]
    gx = np.abs(np.diff(lum, axis=1)).mean(); gy = np.abs(np.diff(lum, axis=0)).mean()
    sat = float((canvas.max(-1) - canvas.min(-1)).mean())
    diag = {"width": W, "height": H, "mean_luminance": round(float(lum.mean()), 4),
            "std_luminance": round(float(lum.std()), 4), "edge_density": round(float(gx + gy), 4),
            "mean_saturation": round(sat, 4), "colorfulness": round(_colorfulness(canvas), 4),
            "layers": layer_diag, "procedural": proc_diag,
            "fraction_covered_by_layers": round(float(sum(l["coverage"] for l in layer_diag)), 3)}
    img = Image.fromarray(F.to_u8(canvas), mode="RGB")
    return img, diag
