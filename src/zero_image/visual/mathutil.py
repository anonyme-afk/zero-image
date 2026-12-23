"""Small numpy math helpers for the visual construction engine."""

from __future__ import annotations

import math
import numpy as np


def normalize(v: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(n, eps)


def vec3(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).reshape(3)


def rot_matrix(rotation_deg) -> np.ndarray:
    """Euler XYZ rotation matrix (degrees): R = Rz @ Ry @ Rx."""
    rx, ry, rz = [math.radians(float(a)) for a in rotation_deg]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


def model_matrix(position=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1)) -> np.ndarray:
    R = rot_matrix(rotation)
    S = np.diag(np.asarray(scale, dtype=np.float32))
    M = np.eye(4, dtype=np.float32)
    M[:3, :3] = R @ S
    M[:3, 3] = vec3(position)
    return M


def transform_vertices(verts: np.ndarray, M: np.ndarray) -> np.ndarray:
    v = np.asarray(verts, dtype=np.float32)
    return v @ M[:3, :3].T + M[:3, 3]


def transform_normals(normals: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Inverse-transpose linear part, then renormalise."""
    A = M[:3, :3]
    try:
        inv = np.linalg.inv(A).T
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(A).T
    return normalize(normals @ inv.T)


def look_at(position, target, up=(0, 1, 0)):
    """Return (right, up, forward) camera basis vectors (forward points at target)."""
    pos = vec3(position)
    fwd = normalize(vec3(target) - pos)
    up_v = vec3(up)
    right = np.cross(fwd, up_v)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    right = normalize(right)
    up2 = normalize(np.cross(right, fwd))
    return right, up2, fwd


def smoothstep(e0: float, e1: float, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, dtype=np.float32), 0.0, None)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055).astype(np.float32)


def color_to_linear_rgb(c) -> np.ndarray:
    """Accept [r,g,b] in 0..1 (sRGB) or 0..255, return linear float32 (3,)."""
    a = np.asarray(c, dtype=np.float32).reshape(-1)[:3]
    if a.max() > 1.5:
        a = a / 255.0
    return srgb_to_linear(np.clip(a, 0.0, 1.0))


def hash_noise(x: np.ndarray, y: np.ndarray, seed: float = 0.0) -> np.ndarray:
    """Cheap deterministic value noise in [0,1] from 2D coordinates (no external deps)."""
    v = np.sin(x * 127.1 + y * 311.7 + seed * 74.7) * 43758.5453
    return (v - np.floor(v)).astype(np.float32)


def value_noise2(x: np.ndarray, y: np.ndarray, seed: float = 0.0) -> np.ndarray:
    """Smooth bilinear value noise."""
    xi = np.floor(x)
    yi = np.floor(y)
    xf = (x - xi).astype(np.float32)
    yf = (y - yi).astype(np.float32)
    u = xf * xf * (3 - 2 * xf)
    v = yf * yf * (3 - 2 * yf)
    a = hash_noise(xi, yi, seed)
    b = hash_noise(xi + 1, yi, seed)
    c = hash_noise(xi, yi + 1, seed)
    d = hash_noise(xi + 1, yi + 1, seed)
    return (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v


def fbm2(x: np.ndarray, y: np.ndarray, octaves: int = 4, seed: float = 0.0, persistence: float = 0.5) -> np.ndarray:
    total = np.zeros(np.broadcast(x, y).shape, dtype=np.float32)
    amp = 1.0
    norm = 0.0
    fx, fy = x, y
    for i in range(octaves):
        total += amp * value_noise2(fx, fy, seed + i * 13.1)
        norm += amp
        amp *= persistence
        fx = fx * 2.03
        fy = fy * 2.03
    return total / norm
