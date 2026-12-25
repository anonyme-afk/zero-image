"""Training-free texture synthesis: procedural micro-tiles + Efros-Freeman image quilting.

No photographs, no datasets: each texture starts from a small *procedural* tile
(value-noise / analytic patterns) and is expanded by quilting patches with
minimum-error boundary cuts (Efros & Freeman, SIGGRAPH 2001).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

__all__ = ["procedural_tile", "quilt", "TEXTURE_KINDS", "texture_for"]

TEXTURE_KINDS = ("wood", "marble", "fabric", "ripple", "stone", "bark", "sand", "cloud", "leaf", "water")


def _fbm2(h: int, w: int, rng: np.random.Generator, octaves: int = 5, base: int = 4, aniso: float = 1.0) -> np.ndarray:
    """Value-noise fbm in [0,1].  aniso stretches the field along x."""
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        gy = max(2, int(base * (2 ** o)))
        gx = max(2, int(base * (2 ** o) * aniso))
        g = rng.random((gy, gx)).astype(np.float32)
        ys = np.linspace(0, gy - 1, h, endpoint=False)
        xs = np.linspace(0, gx - 1, w, endpoint=False)
        y0 = np.floor(ys).astype(int); x0 = np.floor(xs).astype(int)
        y1 = np.minimum(y0 + 1, gy - 1); x1 = np.minimum(x0 + 1, gx - 1)
        fy = (ys - y0)[:, None]; fx = (xs - x0)[None, :]
        fy = fy * fy * (3 - 2 * fy); fx = fx * fx * (3 - 2 * fx)
        a = g[y0][:, x0]; b = g[y0][:, x1]; c = g[y1][:, x0]; d = g[y1][:, x1]
        out += amp * ((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy)
        tot += amp; amp *= 0.5
    return out / tot


def _cells(h: int, w: int, rng: np.random.Generator, n: int = 18) -> tuple[np.ndarray, np.ndarray]:
    """Cellular (Voronoi F1, F2-F1) distances, normalised."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    px = rng.uniform(0, w, n); py = rng.uniform(0, h, n)
    d1 = np.full((h, w), 1e9, np.float32); d2 = np.full((h, w), 1e9, np.float32)
    for i in range(n):
        d = np.sqrt((xx - px[i]) ** 2 + (yy - py[i]) ** 2)
        closer = d < d1
        d2 = np.where(closer, d1, np.minimum(d2, d))
        d1 = np.where(closer, d, d1)
    return d1 / max(1.0, d1.max()), (d2 - d1) / max(1.0, (d2 - d1).max())


def procedural_tile(kind: str, size: int = 128, seed: int = 0) -> np.ndarray:
    """Small procedural RGB tile in [0,1], float32, shape (size, size, 3)."""
    rng = np.random.default_rng(seed * 7919 + sum(ord(c) for c in kind))
    s = int(size)
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32) / s
    if kind == "wood":
        warp = _fbm2(s, s, rng, 4, 3, aniso=0.35)
        rings = 0.5 + 0.5 * np.sin((xx * 9.0 + warp * 4.0) * 2 * np.pi)
        grain = _fbm2(s, s, rng, 4, 6, aniso=0.15)
        v = np.clip(0.55 * rings + 0.45 * grain, 0, 1)
        col = np.stack([0.42 + 0.32 * v, 0.27 + 0.22 * v, 0.14 + 0.12 * v], -1)
    elif kind == "marble":
        turb = _fbm2(s, s, rng, 5, 3)
        veins = np.abs(np.sin((xx * 2.0 + turb * 3.5) * 2 * np.pi)) ** 0.6
        col = np.stack([0.80 + 0.18 * veins, 0.80 + 0.17 * veins, 0.84 + 0.14 * veins], -1) * (0.72 + 0.28 * veins[..., None])
    elif kind == "fabric":
        weave_x = 0.5 + 0.5 * np.sin(xx * 64 * 2 * np.pi)
        weave_y = 0.5 + 0.5 * np.sin(yy * 64 * 2 * np.pi)
        w = 0.5 * weave_x + 0.5 * weave_y
        n = _fbm2(s, s, rng, 3, 8)
        v = np.clip(0.65 * w + 0.35 * n, 0, 1)
        col = np.stack([0.30 + 0.35 * v, 0.32 + 0.34 * v, 0.42 + 0.30 * v], -1)
    elif kind == "ripple":
        n = _fbm2(s, s, rng, 4, 2)
        r = np.sqrt((xx - 0.5) ** 2 + (yy - 0.5) ** 2)
        v = 0.5 + 0.5 * np.sin((r * 22.0 + n * 2.5) * 2 * np.pi)
        col = np.stack([0.08 + 0.22 * v, 0.16 + 0.30 * v, 0.26 + 0.38 * v], -1)
    elif kind == "stone":
        f1, edge = _cells(s, s, rng, 22)
        n = _fbm2(s, s, rng, 4, 5)
        v = np.clip(0.55 * edge + 0.45 * n, 0, 1)
        col = np.stack([0.34 + 0.36 * v, 0.33 + 0.34 * v, 0.32 + 0.33 * v], -1)
    elif kind == "bark":
        n = _fbm2(s, s, rng, 5, 4, aniso=0.18)
        cracks = np.abs(_fbm2(s, s, rng, 3, 5, aniso=0.12) - 0.5) * 2.0
        v = np.clip(0.6 * n + 0.4 * (1 - cracks), 0, 1)
        col = np.stack([0.20 + 0.30 * v, 0.15 + 0.22 * v, 0.10 + 0.14 * v], -1)
    elif kind == "sand":
        n = _fbm2(s, s, rng, 5, 8)
        g = rng.normal(0, 0.05, (s, s)).astype(np.float32)
        v = np.clip(n + g, 0, 1)
        col = np.stack([0.66 + 0.26 * v, 0.56 + 0.24 * v, 0.38 + 0.22 * v], -1)
    elif kind == "cloud":
        n = _fbm2(s, s, rng, 6, 2)
        v = np.clip((n - 0.35) * 1.8, 0, 1)
        col = np.stack([0.62 + 0.34 * v, 0.66 + 0.30 * v, 0.74 + 0.24 * v], -1)
    elif kind == "leaf":
        f1, edge = _cells(s, s, rng, 30)
        vein = np.abs(np.sin(xx * 26 * 2 * np.pi + _fbm2(s, s, rng, 3, 3) * 3.0)) ** 8
        v = np.clip(0.55 * (1 - edge) + 0.45 * vein, 0, 1)
        col = np.stack([0.06 + 0.22 * v, 0.22 + 0.36 * v, 0.07 + 0.14 * v], -1)
    else:  # water
        n1 = _fbm2(s, s, rng, 5, 3, aniso=1.6)
        n2 = _fbm2(s, s, rng, 4, 6)
        v = np.clip(0.6 * n1 + 0.4 * n2, 0, 1)
        col = np.stack([0.05 + 0.18 * v, 0.14 + 0.30 * v, 0.24 + 0.36 * v], -1)
    return np.clip(col, 0.0, 1.0).astype(np.float32)


def _min_cut(err: np.ndarray) -> np.ndarray:
    """Dynamic-programming minimum-error path through a 2D error surface."""
    h, w = err.shape
    cost = err.astype(np.float64).copy()
    back = np.zeros((h, w), np.int32)
    for y in range(1, h):
        prev = cost[y - 1]
        for x in range(w):
            lo, hi = max(0, x - 1), min(w, x + 2)
            k = lo + int(np.argmin(prev[lo:hi]))
            cost[y, x] += prev[k]
            back[y, x] = k
    path = np.zeros(h, np.int32)
    path[-1] = int(np.argmin(cost[-1]))
    for y in range(h - 2, -1, -1):
        path[y] = back[y + 1, path[y + 1]]
    return path


def quilt(tile: np.ndarray, out_h: int, out_w: int, patch: int = 48, overlap: int = 16,
          rng: np.random.Generator | None = None) -> np.ndarray:
    """Efros-Freeman image quilting: tile a procedural texture with min-cut boundaries."""
    rng = rng or np.random.default_rng(0)
    th, tw = tile.shape[:2]
    patch = max(8, min(patch, th, tw))
    overlap = max(2, min(overlap, patch // 2))
    step = patch - overlap
    n_y = int(np.ceil((out_h - overlap) / step)) + 1
    n_x = int(np.ceil((out_w - overlap) / step)) + 1
    out = np.zeros((n_y * step + patch, n_x * step + patch, tile.shape[2]), np.float32)
    ny, nx = th - patch + 1, tw - patch + 1
    # candidate positions in the tile (subsample for speed)
    cand_y = rng.integers(0, max(1, ny), 120)
    cand_x = rng.integers(0, max(1, nx), 120)
    cands = [(int(a), int(b)) for a, b in zip(cand_y, cand_x)]
    for gy in range(n_y):
        for gx in range(n_x):
            y0, x0 = gy * step, gx * step
            if gy == 0 and gx == 0:
                cy, cx = cands[0]
                out[y0:y0 + patch, x0:x0 + patch] = tile[cy:cy + patch, cx:cx + patch]
                continue
            target = out[y0:y0 + patch, x0:x0 + patch]
            best, best_err = None, 1e18
            for cy, cx in cands:
                p = tile[cy:cy + patch, cx:cx + patch]
                e = 0.0
                if gx > 0:
                    e += float(np.mean((p[:, :overlap] - target[:, :overlap]) ** 2))
                if gy > 0:
                    e += float(np.mean((p[:overlap, :] - target[:overlap, :]) ** 2))
                if e < best_err:
                    best_err, best = e, p
            p = best
            # min-cut on the overlap bands: use_p tells which pixels come from the new patch
            use_p = np.ones((patch, patch), bool)
            if gx > 0:
                err_l = np.mean((p[:, :overlap] - target[:, :overlap]) ** 2, axis=2)
                cut = _min_cut(err_l)  # one cut column per row
                for y in range(patch):
                    use_p[y, :cut[y]] = False
            if gy > 0:
                err_t = np.mean((p[:overlap, :] - target[:overlap, :]) ** 2, axis=2).T
                cut = _min_cut(err_t)  # one cut row per column
                for x in range(patch):
                    use_p[:cut[x], x] = False
            out[y0:y0 + patch, x0:x0 + patch] = np.where(use_p[..., None], p, target)
    return np.clip(out[:out_h, :out_w], 0.0, 1.0)


@lru_cache(maxsize=48)
def texture_for(kind: str, size: int = 256, seed: int = 0, patch: int = 40, overlap: int = 12) -> np.ndarray:
    """Quilted texture of the requested kind, cached per (kind, size, seed)."""
    tile = procedural_tile(kind, 128, seed)
    return quilt(tile, size, size, patch=patch, overlap=overlap, rng=np.random.default_rng(seed + 11))
