"""Post-processing: colour grading, bloom, vignette, grain, optical effects, style finishes."""

from __future__ import annotations

import cv2
import numpy as np

from zero_image.rendering.color import RGB, clamp01


def _c(rgb: np.ndarray) -> np.ndarray:
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def color_grade(
    rgb: np.ndarray,
    *,
    saturation: float = 1.0,
    contrast: float = 1.0,
    brightness: float = 0.0,
    temperature: float = 0.0,
    tint: float = 0.0,
    lift: float = 0.0,
    gamma: float = 1.0,
    vibrance: float = 0.0,
    black_point: float = 0.0,
    highlight_rolloff: float = 0.0,
) -> np.ndarray:
    """Vectorised colour grade on float rgb (H,W,3)."""
    x = rgb.astype(np.float32).copy()
    if temperature != 0.0:
        x[..., 0] += 0.10 * temperature
        x[..., 2] -= 0.10 * temperature
    if tint != 0.0:
        x[..., 1] += 0.08 * tint
        x[..., 0] -= 0.04 * tint
        x[..., 2] -= 0.04 * tint
    if brightness != 0.0:
        x += brightness
    if lift != 0.0:
        x = x + lift * (1.0 - x)
    x = np.clip(x, 0.0, 1.0)
    if black_point > 0:
        x = np.clip((x - black_point) / max(1e-4, 1 - black_point), 0, 1)
    if gamma != 1.0:
        x = np.power(np.clip(x, 0, 1), gamma)
    if contrast != 1.0:
        # pivot around mid-grey, keep in range
        x = (x - 0.5) * contrast + 0.5
        x = np.clip(x, 0, 1)
    if saturation != 1.0 or vibrance != 0.0:
        lum = (0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2])[..., None]
        if vibrance != 0.0:
            # vibrance boosts low-saturation pixels more
            sat_est = (x.max(axis=-1) - x.min(axis=-1))[..., None]
            factor = 1.0 + vibrance * (1.0 - sat_est)
            x = lum + (x - lum) * factor
        if saturation != 1.0:
            x = lum + (x - lum) * saturation
        x = np.clip(x, 0, 1)
    if highlight_rolloff > 0:
        # soft filmic shoulder
        k = highlight_rolloff
        x = np.where(x > 0.75, 0.75 + (1 - np.exp(-(x - 0.75) / max(k, 1e-3))) * 0.25, x)
    return _c(x)


def bloom(rgb: np.ndarray, threshold: float = 0.72, sigma: float = 18.0, strength: float = 0.35,
          tint: RGB | None = None) -> np.ndarray:
    x = rgb.astype(np.float32)
    h, w = x.shape[:2]
    # work at half resolution for speed
    small = cv2.resize(x, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    lum = small.max(axis=-1, keepdims=True)
    bright = np.clip((lum - threshold) / max(1e-4, 1 - threshold), 0, 1) * small
    s = max(1.0, sigma / 2.0)
    glow = cv2.GaussianBlur(bright, (0, 0), s)
    glow = cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)
    if tint is not None:
        glow = glow * np.asarray(tint, dtype=np.float32)[None, None, :]
    out = 1.0 - (1.0 - x) * (1.0 - np.clip(glow * strength, 0, 1))
    return _c(out)


def halation(rgb: np.ndarray, strength: float = 0.18, threshold: float = 0.8) -> np.ndarray:
    """Warm red-orange glow around bright areas (film halation)."""
    x = rgb.astype(np.float32)
    lum = x.max(axis=-1, keepdims=True)
    bright = np.clip((lum - threshold) / max(1e-4, 1 - threshold), 0, 1) * x
    glow = cv2.GaussianBlur(bright, (0, 0), 14.0)
    tinted = glow * np.array([1.0, 0.45, 0.25], dtype=np.float32)[None, None, :]
    out = 1.0 - (1.0 - x) * (1.0 - np.clip(tinted * strength, 0, 1))
    return _c(out)


def vignette(rgb: np.ndarray, strength: float = 0.35, radius: float = 0.75, softness: float = 0.55) -> np.ndarray:
    x = rgb.astype(np.float32)
    h, w = x.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - w / 2) / (w / 2)
    ny = (yy - h / 2) / (h / 2)
    d = np.sqrt(nx * nx + ny * ny) / np.sqrt(2.0)
    v = 1.0 - strength * np.clip((d - radius) / max(softness, 1e-3), 0.0, 1.0) ** 1.6
    return _c(x * v[..., None])


def grain(rgb: np.ndarray, rng: np.random.Generator, amount: float = 0.025, size: float = 1.0) -> np.ndarray:
    x = rgb.astype(np.float32)
    h, w = x.shape[:2]
    if amount <= 0:
        return x
    if size > 1.2:
        gh, gw = max(2, int(h / size)), max(2, int(w / size))
        n = rng.normal(0.0, 1.0, (gh, gw)).astype(np.float32)
        n = cv2.resize(n, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        n = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)
    lum = x.mean(axis=-1, keepdims=True)
    # film grain is strongest in midtones
    weight = 0.6 + 0.4 * (1.0 - np.abs(lum * 2 - 1))
    return _c(x + n[..., None] * amount * weight)


def chromatic_aberration(rgb: np.ndarray, shift: float = 1.5) -> np.ndarray:
    x = rgb.astype(np.float32)
    h, w = x.shape[:2]
    if shift <= 0:
        return x
    out = x.copy()
    for ch, s in ((0, shift), (2, -shift)):
        M = np.array([[1, 0, s], [0, 1, 0]], dtype=np.float32)
        out[..., ch] = cv2.warpAffine(x[..., ch], M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return _c(out)


def sharpen(rgb: np.ndarray, amount: float = 0.5, radius: float = 1.2) -> np.ndarray:
    x = rgb.astype(np.float32)
    blur = cv2.GaussianBlur(x, (0, 0), radius)
    return _c(x + (x - blur) * amount)


def unsharp(rgb: np.ndarray, amount: float = 0.6, radius: float = 1.5, threshold: float = 0.0) -> np.ndarray:
    x = rgb.astype(np.float32)
    blur = cv2.GaussianBlur(x, (0, 0), radius)
    diff = x - blur
    if threshold > 0:
        mask = (np.abs(diff) > threshold).astype(np.float32)
        diff = diff * mask
    return _c(x + diff * amount)


def posterize(rgb: np.ndarray, levels: int = 8) -> np.ndarray:
    x = np.clip(rgb, 0, 1)
    return (np.round(x * (levels - 1)) / (levels - 1)).astype(np.float32)


def pixelate(rgb: np.ndarray, block: int = 6) -> np.ndarray:
    x = rgb.astype(np.float32)
    h, w = x.shape[:2]
    small = cv2.resize(x, (max(1, w // block), max(1, h // block)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def paper_texture(rgb: np.ndarray, rng: np.random.Generator, strength: float = 0.12) -> np.ndarray:
    x = rgb.astype(np.float32)
    h, w = x.shape[:2]
    from zero_image.procedural.noise import fbm

    n = fbm(rng, h, w, octaves=4, base=(h / 24.0, w / 24.0), persistence=0.6)
    n = (n - n.mean()) / (n.std() + 1e-6)
    # fine grain of cold-press paper
    fine = rng.normal(0, 1, (h // 2, w // 2)).astype(np.float32)
    fine = cv2.resize(fine, (w, h), interpolation=cv2.INTER_LINEAR)
    tex = n * 0.7 + fine * 0.3
    # paper colour lift
    warm = np.array([0.99, 0.97, 0.93], dtype=np.float32)
    out = x * (1 - strength * 0.25) + warm[None, None, :] * (strength * 0.25)
    out = out + tex[..., None] * strength * 0.12
    return _c(out)


def edge_darken_watercolor(rgb: np.ndarray, strength: float = 0.35) -> np.ndarray:
    """Darken pigment along edges (watercolour edge pooling)."""
    x = rgb.astype(np.float32)
    gray = cv2.cvtColor((np.clip(x, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 40, 120).astype(np.float32) / 255.0
    edges = cv2.GaussianBlur(edges, (0, 0), 1.4)
    return _c(x * (1.0 - edges[..., None] * strength))


def tilt_shift_blur(rgb: np.ndarray, focus_y: float = 0.55, band: float = 0.18, strength: float = 8.0) -> np.ndarray:
    """Cheap depth-of-field-like blur: sharp horizontal band, blurred top and bottom."""
    x = rgb.astype(np.float32)
    h, w = x.shape[:2]
    blur = cv2.GaussianBlur(x, (0, 0), max(0.5, strength))
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    weight = np.clip((np.abs(yy - focus_y) - band) / 0.25, 0.0, 1.0)
    weight = cv2.GaussianBlur(weight.astype(np.float32), (1, 0), 3) if h > 8 else weight
    w3 = weight[..., None]
    return _c(x * (1 - w3) + blur * w3)


def radial_focus_blur(rgb: np.ndarray, center: tuple[float, float] = (0.5, 0.5), focus_radius: float = 0.35,
                      strength: float = 10.0) -> np.ndarray:
    """Blur outside a focus circle (portrait/product bokeh feel)."""
    x = rgb.astype(np.float32)
    h, w = x.shape[:2]
    blur = cv2.GaussianBlur(x, (0, 0), max(0.5, strength))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / w - center[0]) * (w / max(w, h))
    ny = (yy / h - center[1]) * (h / max(w, h))
    d = np.sqrt(nx * nx + ny * ny)
    weight = np.clip((d - focus_radius) / 0.3, 0.0, 1.0)[..., None]
    return _c(x * (1 - weight) + blur * weight)


def scanlines(rgb: np.ndarray, strength: float = 0.12, period: int = 4) -> np.ndarray:
    x = rgb.astype(np.float32)
    h = x.shape[0]
    pat = np.ones((h, 1, 1), dtype=np.float32)
    pat[::period] = 1.0 - strength
    return _c(x * pat)


def oil_paint(rgb: np.ndarray, strength: float = 0.6) -> np.ndarray:
    """Classical stylisation (OpenCV) blended at `strength` for a painted feel."""
    x = np.clip(rgb, 0, 1)
    u8 = (x * 255).astype(np.uint8)
    s1 = cv2.stylization(u8, sigma_s=45, sigma_r=0.35).astype(np.float32) / 255.0
    return _c(x * (1 - strength) + s1 * strength)


def edge_preserving_smooth(rgb: np.ndarray, strength: float = 0.5) -> np.ndarray:
    x = np.clip(rgb, 0, 1)
    u8 = (x * 255).astype(np.uint8)
    f = cv2.edgePreservingFilter(u8, flags=1, sigma_s=40, sigma_r=0.3).astype(np.float32) / 255.0
    return _c(x * (1 - strength) + f * strength)


def style_finish(rgb: np.ndarray, style: str, rng: np.random.Generator, *, darkness: float = 0.0,
                 quality: str = "balanced") -> np.ndarray:
    """Apply the final look for a given style. Keeps global contrast/colour coherent."""
    st = (style or "photorealistic").lower()
    x = _c(rgb)
    if st == "anime":
        x = color_grade(x, saturation=1.18, contrast=1.08, vibrance=0.25, highlight_rolloff=0.6)
        x = bloom(x, threshold=0.8, sigma=10, strength=0.16)
        x = vignette(x, strength=0.12)
    elif st == "watercolor":
        x = edge_preserving_smooth(x, 0.35)
        x = paper_texture(x, rng, 0.35)
        x = edge_darken_watercolor(x, 0.22)
        x = color_grade(x, saturation=0.95, contrast=0.94, brightness=0.02)
        x = vignette(x, strength=0.18)
    elif st == "oil_painting":
        x = oil_paint(x, 0.45 if quality in ("high", "ultra") else 0.3)
        x = color_grade(x, saturation=1.1, contrast=1.08, temperature=0.12, vibrance=0.15)
        x = vignette(x, strength=0.32)
        x = grain(x, rng, 0.02)
    elif st == "noir":
        lum = (0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2])
        lum = np.clip((lum - 0.5) * 1.25 + 0.5, 0, 1)
        x = np.stack([lum, lum, lum], axis=-1)
        x = grain(x, rng, 0.045)
        x = vignette(x, strength=0.5)
    elif st in ("cyberpunk", "synthwave", "neon"):
        x = color_grade(x, saturation=1.28, contrast=1.14, vibrance=0.3)
        x = bloom(x, threshold=0.62, sigma=16, strength=0.4)
        x = chromatic_aberration(x, 1.4)
        x = vignette(x, strength=0.4)
        x = grain(x, rng, 0.02)
    elif st == "pixel_art":
        x = posterize(x, 12)
        x = pixelate(x, 6)
        x = color_grade(x, saturation=1.15, contrast=1.08)
    elif st == "pastel":
        x = color_grade(x, saturation=0.92, contrast=0.9, lift=0.1)
        x = bloom(x, threshold=0.78, sigma=14, strength=0.2)
        x = vignette(x, strength=0.14)
    elif st == "minimalist":
        x = color_grade(x, saturation=0.9, contrast=1.05)
        x = vignette(x, strength=0.12)
    elif st in ("graphic_design", "poster"):
        x = color_grade(x, saturation=1.08, contrast=1.08)
        x = vignette(x, strength=0.2)
    else:  # photorealistic, fantasy, scifi, concept_art...
        if darkness > 0.5:
            x = color_grade(x, saturation=1.06, contrast=1.1, vibrance=0.12)
        else:
            x = color_grade(x, saturation=1.06, contrast=1.07, vibrance=0.12)
        x = bloom(x, threshold=0.74, sigma=16, strength=0.28)
        x = halation(x, 0.1)
        x = vignette(x, strength=0.3)
        x = grain(x, rng, 0.02)
        if quality in ("high", "ultra"):
            x = unsharp(x, 0.25, 1.2)
    return _c(x)
