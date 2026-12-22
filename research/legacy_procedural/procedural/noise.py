"""Seeded procedural noise: value noise, fBm, ridged/turbulent fBm, 1D fBm, Worley.

All functions are deterministic given the NumPy Generator and vectorised (no per-pixel
Python loops).
"""

from __future__ import annotations

import cv2
import numpy as np


def value_noise_2d(rng: np.random.Generator, h: int, w: int, cells_y: int, cells_x: int) -> np.ndarray:
    """Smooth value noise in [0,1], shape (h, w)."""
    cells_y = max(1, int(cells_y))
    cells_x = max(1, int(cells_x))
    grid = rng.random((cells_y + 1, cells_x + 1)).astype(np.float32)
    out = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(out, 0.0, 1.0)


def fbm(
    rng: np.random.Generator,
    h: int,
    w: int,
    octaves: int = 5,
    base: tuple[float, float] = (4, 4),
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    ridged: bool = False,
    billow: bool = False,
) -> np.ndarray:
    """Fractal Brownian motion in [0,1] (h, w)."""
    total = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    cy, cx = float(base[0]), float(base[1])
    for _ in range(max(1, octaves)):
        n = value_noise_2d(rng, h, w, round(cy), round(cx))
        if ridged:
            n = 1.0 - np.abs(n * 2.0 - 1.0)
        elif billow:
            n = np.abs(n * 2.0 - 1.0)
        total += amp * n
        norm += amp
        amp *= persistence
        cy *= lacunarity
        cx *= lacunarity
    return np.clip(total / max(norm, 1e-6), 0.0, 1.0)


def _cosine_interp_1d(vals: np.ndarray, n: int) -> np.ndarray:
    x = np.linspace(0, len(vals) - 1, n)
    i = np.floor(x).astype(int)
    i = np.clip(i, 0, len(vals) - 2)
    f = (x - i).astype(np.float32)
    f = f * f * (3.0 - 2.0 * f)
    return vals[i] * (1 - f) + vals[i + 1] * f


def fbm_1d(
    rng: np.random.Generator,
    n: int,
    octaves: int = 5,
    base_cells: int = 4,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    ridged: bool = False,
) -> np.ndarray:
    """1D fractal noise in [0,1] of length n (used for mountain ridges, skylines)."""
    total = np.zeros(n, dtype=np.float32)
    amp = 1.0
    norm = 0.0
    cells = float(base_cells)
    for _ in range(max(1, octaves)):
        c = max(2, int(round(cells)))
        vals = rng.random(c + 1).astype(np.float32)
        line = _cosine_interp_1d(vals, n)
        if ridged:
            line = 1.0 - np.abs(line * 2.0 - 1.0)
        total += amp * line
        norm += amp
        amp *= persistence
        cells *= lacunarity
    return np.clip(total / max(norm, 1e-6), 0.0, 1.0)


def worley_2d(rng: np.random.Generator, h: int, w: int, cells: int) -> np.ndarray:
    """Worley (cellular) F1 distance field normalised to [0,1]."""
    cells = max(1, int(cells))
    pts_y = (np.arange(cells)[:, None] + rng.random((cells, cells))) / cells
    pts_x = (np.arange(cells)[None, :] + rng.random((cells, cells))) / cells
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    xx = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    best = np.full((h, w), 1e9, dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cy = np.floor(yy * cells) + dy
            cx = np.floor(xx * cells) + dx
            iy = np.mod(cy.astype(int), cells)
            ix = np.mod(cx.astype(int), cells)
            py = pts_y[iy, ix] + (cy - iy) / cells
            px = pts_x[iy, ix] + (cx - ix) / cells
            d = (yy - py) ** 2 + (xx - px) ** 2
            best = np.minimum(best, d)
    d = np.sqrt(best) * cells
    return np.clip(d, 0.0, 1.0)


def warp_field(field: np.ndarray, dx: np.ndarray, dy: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Domain-warp a 2D field by displacement fields (in pixels)."""
    h, w = field.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = xx + dx * strength
    map_y = yy + dy * strength
    return cv2.remap(field, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
