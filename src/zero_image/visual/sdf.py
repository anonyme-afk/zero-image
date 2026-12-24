"""SDF ray-marching renderer — physically based shading of implicit 3D geometry on the CPU.

Why this module: a 2D polygon painter produces flat, vector-like images.  Photographic-looking
output needs *3D geometry + light transport*: perspective, occlusion, soft shadows, reflections,
roughness, micro-detail.  This module renders a scene described as **signed distance fields**
(SDF) with a vectorised NumPy sphere-tracer:

* primitives: sphere, ellipsoid, box, round box, capsule, cylinder, cone, torus, plane, gyroid,
  with smooth union / subtraction / intersection (polynomial smin), domain repetition (infinite
  arrays) and optional fractal displacement;
* shading: Cook-Torrance GGX specular + Lambert diffuse, directional and point lights,
  hemisphere ambient, SDF ambient occlusion, SDF soft shadows (penumbra), one-bounce reflections
  for smooth/metallic materials, exponential fog, procedural albedo noise and bump;
* camera: look-at, roll, depth of field (lens aperture + focus distance), 2×2 or 3×3 stratified
  supersampling, ACES filmic tone mapping, vignette, grain.

Everything is computed by this code with NumPy: no photo, no reference image, no GPU, no
pretrained model, no external renderer.  A scene is a plain JSON-serialisable dict (see
``validate_sdf_scene``), so the connected LLM can build it directly or through a sandboxed
program that assigns ``scene``.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from PIL import Image

MAX_RES = 1280
MAX_OBJECTS = 96
CHUNK = 60_000  # pixels processed per vectorised block (bounds memory)


class SdfError(ValueError):
    """Raised when an SDF scene is invalid."""


# ============================================================================== noise
def _hash3(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: float = 0.0) -> np.ndarray:
    h = np.sin(ix * 127.1 + iy * 311.7 + iz * 74.7 + seed * 13.37) * 43758.5453123
    return h - np.floor(h)


def _vnoise3(p: np.ndarray, seed: float = 0.0) -> np.ndarray:
    """Value noise in [0,1] on (N,3) points."""
    fl = np.floor(p)
    f = p - fl
    ix, iy, iz = fl[:, 0], fl[:, 1], fl[:, 2]
    u = f * f * (3.0 - 2.0 * f)
    out = np.zeros(len(p), np.float32)
    for dx in (0, 1):
        wx = u[:, 0] if dx else 1.0 - u[:, 0]
        for dy in (0, 1):
            wy = u[:, 1] if dy else 1.0 - u[:, 1]
            for dz in (0, 1):
                wz = u[:, 2] if dz else 1.0 - u[:, 2]
                out += wx * wy * wz * _hash3(ix + dx, iy + dy, iz + dz, seed).astype(np.float32)
    return out


def fbm3(p: np.ndarray, octaves: int = 4, seed: float = 0.0, lacunarity: float = 2.0, gain: float = 0.5) -> np.ndarray:
    """Fractal value noise in [0,1] on (N,3) points."""
    amp, freq, total, norm = 1.0, 1.0, np.zeros(len(p), np.float32), 0.0
    q = p.astype(np.float32).copy()
    for _ in range(max(1, int(octaves))):
        total += amp * _vnoise3(q * freq, seed + freq)
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / max(norm, 1e-6)


# ============================================================================== scene schema
DEFAULT_MATERIAL = {"albedo": [0.7, 0.7, 0.7], "roughness": 0.55, "metallic": 0.0, "emission": [0.0, 0.0, 0.0],
                    "emission_strength": 0.0, "noise": None, "bump": 0.0, "clearcoat": 0.0}
PRIMITIVES = ("sphere", "ellipsoid", "box", "roundbox", "capsule", "cylinder", "cone", "torus", "plane", "gyroid")
OPS = ("union", "smooth", "subtract", "intersect")


def _vec3(v, name: str) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise SdfError(f"{name} must be [x,y,z]")
    out = [float(x) for x in v]
    if not all(math.isfinite(x) for x in out):
        raise SdfError(f"{name} must be finite")
    return out


def _col(v, name: str) -> list[float]:
    c = _vec3(v, name)
    if any(x < 0.0 or x > 8.0 for x in c):
        raise SdfError(f"{name} components must be in [0, 8]")
    return c


def validate_material(name: str, m: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(m, dict):
        raise SdfError(f"material {name!r} must be an object")
    out = dict(DEFAULT_MATERIAL)
    out.update({k: m[k] for k in m if k in out or k == "name"})
    out["albedo"] = _col(out.get("albedo", [0.7, 0.7, 0.7]), f"material {name}.albedo")
    out["roughness"] = float(np.clip(float(out.get("roughness", 0.55)), 0.02, 1.0))
    out["metallic"] = float(np.clip(float(out.get("metallic", 0.0)), 0.0, 1.0))
    out["emission"] = _col(out.get("emission", [0.0, 0.0, 0.0]), f"material {name}.emission")
    out["emission_strength"] = float(max(0.0, float(out.get("emission_strength", 0.0))))
    out["bump"] = float(np.clip(float(out.get("bump", 0.0)), 0.0, 1.0))
    out["clearcoat"] = float(np.clip(float(out.get("clearcoat", 0.0)), 0.0, 1.0))
    noise = out.get("noise")
    if noise is not None:
        if not isinstance(noise, dict):
            raise SdfError(f"material {name}.noise must be an object")
        out["noise"] = {"scale": float(noise.get("scale", 4.0)), "amount": float(np.clip(float(noise.get("amount", 0.25)), 0.0, 1.0)),
                        "octaves": int(np.clip(int(noise.get("octaves", 4)), 1, 7)), "seed": float(noise.get("seed", 0.0)),
                        "color": _col(noise.get("color", [1.0, 1.0, 1.0]), f"material {name}.noise.color")}
    else:
        out["noise"] = None
    out.pop("name", None)
    return out


def _validate_object(i: int, o: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(o, dict):
        raise SdfError(f"object {i} must be an object")
    typ = str(o.get("type", "")).lower()
    if typ not in PRIMITIVES:
        raise SdfError(f"object {i}: unknown primitive {typ!r} (use one of {', '.join(PRIMITIVES)})")
    op = str(o.get("op", "union")).lower()
    if op not in OPS:
        raise SdfError(f"object {i}: op must be one of {OPS}")
    out: dict[str, Any] = {"id": str(o.get("id") or f"obj{i}")[:48], "type": typ, "op": op,
                           "material": str(o.get("material") or "default"), "k": float(o.get("k", 0.2)),
                           "center": _vec3(o.get("center", [0, 0, 0]), f"object {i}.center"),
                           "rotation": _vec3(o.get("rotation", [0, 0, 0]), f"object {i}.rotation"),
                           "repeat": None, "displace": None, "bounds": None}
    if o.get("repeat") is not None:
        r = o["repeat"]
        if not isinstance(r, (list, tuple)) or len(r) != 3:
            raise SdfError(f"object {i}.repeat must be [rx,ry,rz]")
        rr = [float(x) for x in r]
        if any(x != 0.0 and abs(x) < 1e-4 for x in rr):
            raise SdfError(f"object {i}.repeat cells must be 0 (no repetition) or >= 1e-4")
        out["repeat"] = rr
    if o.get("displace") is not None:
        d = o["displace"]
        if not isinstance(d, dict):
            raise SdfError(f"object {i}.displace must be an object")
        out["displace"] = {"amount": float(d.get("amount", 0.05)), "scale": float(d.get("scale", 2.0)),
                           "octaves": int(np.clip(int(d.get("octaves", 4)), 1, 7)), "seed": float(d.get("seed", 0.0))}
    if o.get("bounds") is not None:
        b = o["bounds"]
        if not isinstance(b, (list, tuple)) or len(b) != 3:
            raise SdfError(f"object {i}.bounds must be [rx,ry,rz] (bounding half-extents for domain repetition)")
        out["bounds"] = [float(x) for x in b]
    # primitive parameters
    for key in ("radius", "rx", "ry", "rz", "r1", "r2", "half_height", "angle", "thickness", "height",
                "minor", "major", "scale", "round"):
        if key in o:
            out[key] = float(o[key])
    for key, default in (("size", [1.0, 1.0, 1.0]), ("normal", [0.0, 1.0, 0.0])):
        if key in o:
            out[key] = _vec3(o[key], f"object {i}.{key}")
        elif key == "size" and typ in ("box", "roundbox", "ellipsoid"):
            out[key] = default
    return out


def validate_sdf_scene(scene: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(scene, dict):
        raise SdfError("scene must be an object")
    cam = scene.get("camera") or {}
    camera = {"position": _vec3(cam.get("position", [0.0, 1.4, -4.2]), "camera.position"),
              "target": _vec3(cam.get("target", [0.0, 0.8, 0.0]), "camera.target"),
              "up": _vec3(cam.get("up", [0.0, 1.0, 0.0]), "camera.up"),
              "fov": float(np.clip(float(cam.get("fov", 42.0)), 8.0, 120.0)),
              "aperture": float(max(0.0, float(cam.get("aperture", 0.0)))),
              "focus": float(max(0.0, float(cam.get("focus", 0.0)))),
              "roll": float(cam.get("roll", 0.0))}
    env_in = scene.get("environment") or {}
    env = {"sky_top": _col(env_in.get("sky_top", [0.10, 0.24, 0.55]), "environment.sky_top"),
           "sky_horizon": _col(env_in.get("sky_horizon", [0.72, 0.80, 0.90]), "environment.sky_horizon"),
           "ground": _col(env_in.get("ground", [0.18, 0.18, 0.17]), "environment.ground"),
           "ambient": float(max(0.0, float(env_in.get("ambient", 0.30)))),
           "fog_density": float(max(0.0, float(env_in.get("fog_density", 0.0)))),
           "fog_color": _col(env_in.get("fog_color", [0.72, 0.80, 0.90]), "environment.fog_color"),
           "exposure": float(np.clip(float(env_in.get("exposure", 1.0)), 0.05, 16.0)),
           "sun_dir": _vec3(env_in.get("sun_dir", [0.45, 0.55, 0.35]), "environment.sun_dir")}
    lights = []
    for i, li in enumerate(scene.get("lights") or []):
        if not isinstance(li, dict):
            raise SdfError(f"light {i} must be an object")
        typ = str(li.get("type", "directional")).lower()
        if typ not in ("directional", "point"):
            raise SdfError(f"light {i}: type must be directional or point")
        light = {"type": typ, "color": _col(li.get("color", [1.0, 0.96, 0.9]), f"light {i}.color"),
                 "intensity": float(max(0.0, float(li.get("intensity", 3.0))))}
        if typ == "directional":
            light["direction"] = _vec3(li.get("direction", [0.4, -0.6, 0.4]), f"light {i}.direction")
        else:
            light["position"] = _vec3(li.get("position", [2.0, 3.0, 2.0]), f"light {i}.position")
            light["radius"] = float(max(0.0, float(li.get("radius", 0.2))))
        lights.append(light)
    mats_in = scene.get("materials") or {}
    if not isinstance(mats_in, dict):
        raise SdfError("materials must be an object")
    materials = {"default": validate_material("default", {})}
    for name, m in mats_in.items():
        materials[str(name)] = validate_material(str(name), m)
    objs = scene.get("objects") or []
    if not isinstance(objs, list) or not objs:
        raise SdfError("objects must be a non-empty list")
    if len(objs) > MAX_OBJECTS:
        raise SdfError(f"too many objects ({len(objs)} > {MAX_OBJECTS})")
    objects = [_validate_object(i, o) for i, o in enumerate(objs)]
    for o in objects:
        if o["material"] not in materials:
            raise SdfError(f"object {o['id']}: unknown material {o['material']!r}")
    r = scene.get("render") or {}
    render = {"width": int(np.clip(int(r.get("width", 480)), 64, MAX_RES)),
              "height": int(np.clip(int(r.get("height", 320)), 64, MAX_RES)),
              "aa": int(np.clip(int(r.get("aa", 1)), 1, 3)),
              "steps": int(np.clip(int(r.get("steps", 96)), 16, 400)),
              "max_dist": float(r.get("max_dist", 60.0)),
              "reflections": bool(r.get("reflections", True)),
              "shadows": bool(r.get("shadows", True)),
              "ao": bool(r.get("ao", True)),
              "vignette": float(np.clip(float(r.get("vignette", 0.22)), 0.0, 1.0)),
              "grain": float(np.clip(float(r.get("grain", 0.008)), 0.0, 0.2)),
              "saturation": float(np.clip(float(r.get("saturation", 1.05)), 0.0, 3.0))}
    return {"name": str(scene.get("name", "sdf scene"))[:120], "camera": camera, "environment": env,
            "lights": lights, "materials": materials, "objects": objects, "render": render}


# ============================================================================== SDF evaluation
class _Compiled:
    def __init__(self, sc: dict[str, Any]):
        self.sc = sc
        self.objs = sc["objects"]
        self.mats = sc["materials"]
        self.mat_names = list(self.mats.keys())
        self.mat_index = {n: i for i, n in enumerate(self.mat_names)}
        # precompute rotation matrices (XYZ Euler degrees) and inverses
        self.rot = []
        for o in self.objs:
            rx, ry, rz = [math.radians(a) for a in o["rotation"]]
            cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
            R = np.array([[cy * cz, cz * sx * sy - cx * sz, cx * cz * sy + sx * sz],
                          [cy * sz, cx * cz + sx * sy * sz, cx * sy * sz - cz * sx],
                          [-sy, cy * sx, cx * cy]], np.float32)
            self.rot.append(R)  # world → local: (p - c) @ R

    # --- one primitive distance (points already in the object local frame, recentred)
    def _prim(self, o: dict[str, Any], p: np.ndarray) -> np.ndarray:
        t = o["type"]
        if t == "sphere":
            return np.linalg.norm(p, axis=1) - float(o.get("radius", 1.0))
        if t == "ellipsoid":
            r = np.array(o.get("size", [1.0, 1.0, 1.0]), np.float32)
            k0 = np.linalg.norm(p / r, axis=1)
            k1 = np.linalg.norm(p / (r * r), axis=1)
            return np.where(k1 > 1e-6, k0 * (k0 - 1.0) / np.maximum(k1, 1e-6), -min(r))
        if t in ("box", "roundbox"):
            half = np.array(o.get("size", [1.0, 1.0, 1.0]), np.float32) * 0.5
            q = np.abs(p) - half
            out = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)
            if t == "roundbox":
                out = out - float(o.get("round", 0.05))
            return out
        if t == "capsule":
            h = float(o.get("half_height", 0.5))
            rad = float(o.get("radius", 0.2))
            py = np.clip(p[:, 1], -h, h)
            d = p.copy()
            d[:, 1] -= py
            return np.linalg.norm(d, axis=1) - rad
        if t == "cylinder":
            rad = float(o.get("radius", 0.5))
            h = float(o.get("height", 1.0)) * 0.5
            dx = np.sqrt(p[:, 0] ** 2 + p[:, 2] ** 2) - rad
            dy = np.abs(p[:, 1]) - h
            return np.minimum(np.maximum(dx, dy), 0.0) + np.linalg.norm(np.maximum(np.stack([dx, dy], 1), 0.0), axis=1)
        if t == "cone":
            rad = float(o.get("radius", 0.5))
            h = float(o.get("height", 1.0))
            # capped cone along +y, base at y=0
            q = p - np.array([0.0, h * 0.5, 0.0], np.float32)
            qx = np.sqrt(q[:, 0] ** 2 + q[:, 2] ** 2)
            qy = q[:, 1]
            return np.maximum(qx - rad * (0.5 - qy / h), np.abs(qy) - h * 0.5)
        if t == "torus":
            R = float(o.get("major", 0.6))
            r = float(o.get("minor", 0.2))
            qx = np.sqrt(p[:, 0] ** 2 + p[:, 2] ** 2) - R
            return np.sqrt(qx * qx + p[:, 1] ** 2) - r
        if t == "plane":
            n = np.array(o.get("normal", [0.0, 1.0, 0.0]), np.float32)
            n = n / max(float(np.linalg.norm(n)), 1e-8)
            return p @ n
        if t == "gyroid":
            fr = float(o.get("scale", 1.0))
            th = float(o.get("thickness", 0.15))
            x, y, z = p[:, 0] * fr, p[:, 1] * fr, p[:, 2] * fr
            g = np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)
            return (np.abs(g) - th) / fr
        raise SdfError(f"unknown primitive {t!r}")

    def distance(self, P: np.ndarray, need_material: bool = False):
        """Evaluate the combined SDF at (N,3) points.  Returns d (N,) or (d, mat_idx)."""
        n = len(P)
        d = np.full(n, 1e9, np.float32)
        mid = np.zeros(n, np.int32)
        for idx, o in enumerate(self.objs):
            p = P - np.array(o["center"], np.float32)
            if o["repeat"] is not None:
                rep = np.array(o["repeat"], np.float32)
                q = p.copy()
                mask = rep > 0.0
                if np.any(mask):
                    # domain repetition: fold into the central cell
                    cell = np.where(mask, rep, 1.0)
                    q = p - cell * np.round(p / cell)
                p = q
            R = self.rot[idx]
            p = p @ R  # world→local (inverse rotation of the object)
            di = self._prim(o, p)
            if o["displace"] is not None:
                dp = o["displace"]
                nz = fbm3(p * dp["scale"], dp["octaves"], dp["seed"]) - 0.5
                di = di + nz * (2.0 * dp["amount"])
            if o["repeat"] is not None and o["bounds"] is not None:
                # fade repetition outside the bounding box (avoid an infinite lattice)
                b = np.array(o["bounds"], np.float32)
                q2 = np.maximum(np.abs(P - np.array(o["center"], np.float32)) - b, 0.0)
                di = np.maximum(di, np.linalg.norm(q2, axis=1))
            op = o["op"]
            if op == "union":
                take = di < d
                d = np.where(take, di, d)
                if need_material:
                    mid = np.where(take, idx, mid)
            elif op == "smooth":
                k = max(1e-4, o["k"])
                h = np.clip(0.5 + 0.5 * (d - di) / k, 0.0, 1.0)
                dn = d * (1.0 - h) + di * h - k * h * (1.0 - h)
                if need_material:
                    mid = np.where(di < d, idx, mid)
                d = dn
            elif op == "subtract":
                di = -di
                take = di > d
                d = np.where(take, di, d)
            elif op == "intersect":
                take = di > d
                d = np.where(take, d, di)
                if need_material:
                    mid = np.where(take, mid, idx)
        return (d, mid) if need_material else d

    def material_of(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, mid = self.distance(P, need_material=True)
        idx_obj = np.clip(mid, 0, len(self.objs) - 1)
        names = [o["material"] for o in self.objs]
        mat_ids = np.array([self.mat_index[n] for n in names], np.int32)
        return mat_ids[idx_obj], idx_obj


# ============================================================================== normals & shading
def _normal(c: _Compiled, P: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    k = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], np.float32)
    n = np.zeros((len(P), 3), np.float32)
    for i in range(4):
        n += k[i][None, :] * c.distance(P + k[i][None, :] * eps)[:, None]
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)


def _ao(c: _Compiled, P: np.ndarray, N: np.ndarray) -> np.ndarray:
    occ = np.zeros(len(P), np.float32)
    sca = 1.0
    for i in range(5):
        h = 0.01 + 0.045 * i
        d = c.distance(P + N * h)
        occ += np.clip((h - d), 0.0, 1.0) * sca
        sca *= 0.72
    return np.clip(1.0 - 1.8 * occ, 0.12, 1.0)


def _soft_shadow(c: _Compiled, O: np.ndarray, Ldir: np.ndarray, steps: int = 32, max_d: float = 18.0,
                 k: float = 12.0) -> np.ndarray:
    res = np.ones(len(O), np.float32)
    t = np.full(len(O), 0.02, np.float32)
    active = np.ones(len(O), bool)
    for _ in range(steps):
        if not active.any():
            break
        P = O + Ldir * t[:, None]
        h = c.distance(P)
        r = np.minimum(res, np.clip(k * h / np.maximum(t, 1e-4), 0.0, 1.0))
        res = np.where(active, r, res)
        t = np.where(active, t + np.clip(h, 0.01, 0.5), t)
        active = active & (h > 1e-3) & (t < max_d)
    return np.clip(res, 0.0, 1.0)


def _march(c: _Compiled, O: np.ndarray, D: np.ndarray, steps: int, max_d: float):
    t = np.full(len(O), 0.02, np.float32)
    hit = np.zeros(len(O), bool)
    active = np.ones(len(O), bool)
    for _ in range(steps):
        if not active.any():
            break
        P = O + D * t[:, None]
        d = c.distance(P)
        h = d < 5e-4
        hit = hit | (active & h)
        t = np.where(active, t + np.clip(d * 0.92, 0.002, 2.0), t)
        active = active & (~h) & (t < max_d)
    return t, hit


def _ggx(N: np.ndarray, V: np.ndarray, L: np.ndarray, albedo: np.ndarray, rough: np.ndarray, metal: np.ndarray,
         clearcoat: np.ndarray | None = None) -> np.ndarray:
    """Cook-Torrance GGX direct lighting term (already multiplied by N·L)."""
    n_dot_l = np.clip(np.sum(N * L, axis=1), 0.0, 1.0)
    n_dot_v = np.clip(np.sum(N * V, axis=1), 1e-3, 1.0)
    H = L + V
    H = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-8)
    n_dot_h = np.clip(np.sum(N * H, axis=1), 0.0, 1.0)
    v_dot_h = np.clip(np.sum(V * H, axis=1), 0.0, 1.0)
    a = np.maximum(rough * rough, 0.002)
    a2 = a * a
    denom = (n_dot_h * n_dot_h) * (a2 - 1.0) + 1.0
    D_ggx = a2 / np.maximum(math.pi * denom * denom, 1e-6)
    k = (rough + 1.0) ** 2 / 8.0
    G1 = n_dot_v / (n_dot_v * (1.0 - k) + k)
    G2 = n_dot_l / (n_dot_l * (1.0 - k) + k)
    G = G1 * G2
    f0 = 0.04 * (1.0 - metal[:, None]) + albedo * metal[:, None]
    F = f0 + (1.0 - f0) * np.power(1.0 - v_dot_h, 5.0)[:, None]
    spec = (D_ggx * G / np.maximum(4.0 * n_dot_v * n_dot_l, 1e-4))[:, None] * F
    kd = (1.0 - F) * (1.0 - metal[:, None])
    diff = kd * albedo / math.pi
    out = (diff + spec) * (n_dot_l * math.pi)[:, None]
    if clearcoat is not None and np.any(clearcoat > 0.001):
        a_c = np.maximum(0.02, 0.08) ** 2
        den_c = (n_dot_h * n_dot_h) * (a_c - 1.0) + 1.0
        Dc = a_c / np.maximum(math.pi * den_c * den_c, 1e-6)
        Fc = 0.04 + 0.96 * np.power(1.0 - v_dot_h, 5.0)
        cc = (Dc * G * 0.25 / np.maximum(n_dot_v * n_dot_l, 1e-4)) * Fc * clearcoat
        out = out + (cc * n_dot_l)[:, None]
    return out


def _sky(env: dict[str, Any], D: np.ndarray) -> np.ndarray:
    t = np.clip(D[:, 1] * 0.5 + 0.5, 0.0, 1.0)
    top = np.array(env["sky_top"], np.float32)
    hor = np.array(env["sky_horizon"], np.float32)
    gnd = np.array(env["ground"], np.float32)
    up = np.clip(D[:, 1], 0.0, 1.0)[:, None]
    sky_c = hor * (1.0 - np.power(up, 0.55)) + top * np.power(up, 0.55)
    below = (D[:, 1] < 0.0)[:, None]
    out = np.where(below, gnd[None, :] * 0.6 + hor[None, :] * 0.25, sky_c)
    # sun disc + glow
    sun_dir = np.array(env["sun_dir"], np.float32)
    sun_dir = sun_dir / max(float(np.linalg.norm(sun_dir)), 1e-8)
    sd = np.clip(D @ sun_dir, 0.0, 1.0)
    disc = np.power(sd, 2400.0) * 18.0 + np.power(sd, 90.0) * 0.5 + np.power(sd, 8.0) * 0.12
    out = out + disc[:, None] * np.array([1.0, 0.92, 0.78], np.float32)[None, :]
    return out.astype(np.float32)


def _surface_material(c: _Compiled, P: np.ndarray, mat_ids: np.ndarray):
    """Resolve per-pixel material parameters + procedural albedo noise."""
    n = len(P)
    albedo = np.zeros((n, 3), np.float32)
    rough = np.zeros(n, np.float32)
    metal = np.zeros(n, np.float32)
    emis = np.zeros((n, 3), np.float32)
    bump = np.zeros(n, np.float32)
    coat = np.zeros(n, np.float32)
    for mi, name in enumerate(c.mat_names):
        sel = mat_ids == mi
        if not sel.any():
            continue
        m = c.mats[name]
        base = np.array(m["albedo"], np.float32)
        a = np.broadcast_to(base[None, :], (int(sel.sum()), 3)).copy()
        nz = m.get("noise")
        if nz is not None:
            v = fbm3(P[sel] * nz["scale"], nz["octaves"], nz["seed"])
            col = np.array(nz["color"], np.float32)
            mixv = (v - 0.5)[:, None] * 2.0 * nz["amount"]
            a = np.clip(a + mixv * col[None, :] * np.maximum(a, 0.15), 0.0, 1.0)
        albedo[sel] = a
        rough[sel] = m["roughness"]
        metal[sel] = m["metallic"]
        emis[sel] = np.array(m["emission"], np.float32) * float(m["emission_strength"])
        bump[sel] = m["bump"]
        coat[sel] = m["clearcoat"]
    return albedo, rough, metal, emis, bump, coat


# ============================================================================== renderer
def render_sdf(scene: dict[str, Any], *, quality: str | None = None, width: int | None = None,
               height: int | None = None, seed: int = 0) -> tuple[Image.Image, dict[str, Any]]:
    """Render an SDF scene with the CPU sphere tracer.  Returns (PIL image, diagnostics)."""
    from zero_image.visual.program import SceneProgramError, run_program_sandboxed  # noqa: F401
    t0 = time.time()
    sc = validate_sdf_scene(scene)
    r = sc["render"]
    if quality:
        q = str(quality).lower()
        if q == "draft":
            r["aa"] = 1
            r["steps"] = min(r["steps"], 64)
            r["reflections"] = False
        elif q == "standard":
            r["aa"] = max(1, min(r["aa"], 2))
            r["steps"] = max(r["steps"], 96)
        elif q == "high":
            r["aa"] = 2
            r["steps"] = max(r["steps"], 160)
            r["reflections"] = True
        else:
            raise SdfError("quality must be draft, standard or high")
    W = int(width or r["width"])
    H = int(height or r["height"])
    if not (32 <= W <= MAX_RES and 32 <= H <= MAX_RES):
        raise SdfError(f"width and height must be in [32, {MAX_RES}]")
    aa = int(r["aa"])
    c = _Compiled(sc)
    cam = sc["camera"]
    env = sc["environment"]

    pos = np.array(cam["position"], np.float32)
    tgt = np.array(cam["target"], np.float32)
    up = np.array(cam["up"], np.float32)
    fwd = tgt - pos
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-8)
    right = np.cross(fwd, up)
    rn = float(np.linalg.norm(right))
    if rn < 1e-6:
        right = np.array([1.0, 0.0, 0.0], np.float32)
    else:
        right = right / rn
    upv = np.cross(right, fwd)
    if abs(cam["roll"]) > 1e-6:
        a = math.radians(cam["roll"])
        cr, sr = math.cos(a), math.sin(a)
        right, upv = right * cr + upv * sr, upv * cr - right * sr
    aspect = W / float(H)
    tf = math.tan(math.radians(cam["fov"]) * 0.5)

    rgb_acc = np.zeros((H * W, 3), np.float32)
    hit_acc = np.zeros(H * W, np.float32)
    depth_acc = np.zeros(H * W, np.float32)
    n_samples = aa * aa
    rng = np.random.default_rng(seed if seed else 12345)
    pix_idx = np.arange(H * W, dtype=np.float64)

    # stratified sample offsets
    offs = []
    for sy in range(aa):
        for sx in range(aa):
            offs.append(((sx + 0.5) / aa, (sy + 0.5) / aa))

    for (ox, oy) in offs:
        px = (pix_idx % W).astype(np.float32) + float(ox)
        py = (pix_idx // W).astype(np.float32) + float(oy)
        ndc_x = (px / W * 2.0 - 1.0) * tf * aspect
        ndc_y = (1.0 - py / H * 2.0) * tf
        D = fwd[None, :] + ndc_x[:, None] * right[None, :] + ndc_y[:, None] * upv[None, :]
        D = D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-8)
        D = D.astype(np.float32)
        O = np.broadcast_to(pos[None, :], D.shape).astype(np.float32).copy()
        if cam["aperture"] > 0.0 and cam["focus"] > 0.0:
            # thin-lens depth of field: jitter the origin on the aperture disc around the focus point
            focal = pos[None, :] + D * cam["focus"]
            ang = rng.uniform(0.0, 2.0 * math.pi, len(D)).astype(np.float32)
            rad = np.sqrt(rng.uniform(0.0, 1.0, len(D))).astype(np.float32) * cam["aperture"]
            jit = (np.cos(ang) * rad)[:, None] * right[None, :] + (np.sin(ang) * rad)[:, None] * upv[None, :]
            O = pos[None, :] + jit
            D = focal - O
            D = D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-8)

        col = np.zeros((H * W, 3), np.float32)
        hit_m = np.zeros(H * W, bool)
        depth_m = np.zeros(H * W, np.float32)
        for start in range(0, H * W, CHUNK):
            sl = slice(start, min(H * W, start + CHUNK))
            Oi, Di = O[sl], D[sl]
            t, hit = _march(c, Oi, Di, r["steps"], r["max_dist"])
            sky = _sky(env, Di)
            out = sky.copy()
            hh = np.nonzero(hit)[0]
            if hh.size:
                Ph = Oi[hh] + Di[hh] * t[hh, None]
                N = _normal(c, Ph)
                V = -Di[hh]
                mat_ids, _ = c.material_of(Ph)
                albedo, rough, metal, emis, bump, coat = _surface_material(c, Ph, mat_ids)
                if np.any(bump > 0.0):
                    bs = 26.0
                    bvec = np.stack([
                        fbm3(Ph * bs, 3, 11.0) - 0.5,
                        fbm3(Ph * bs + 5.0, 3, 17.0) - 0.5,
                        fbm3(Ph * bs + 9.0, 3, 23.0) - 0.5], axis=1)
                    N = N + bvec * (bump * 0.9)[:, None]
                    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-8)
                ao = _ao(c, Ph, N) if r["ao"] else np.ones(len(hh), np.float32)
                # ambient hemisphere
                sky_amb = (np.array(env["sky_horizon"], np.float32) * 0.55 +
                           np.array(env["sky_top"], np.float32) * 0.45)
                gnd_amb = np.array(env["ground"], np.float32)
                hemi = (0.5 + 0.5 * N[:, 1])[:, None]
                amb = (gnd_amb[None, :] * (1.0 - hemi) + sky_amb[None, :] * hemi) * float(env["ambient"])
                colr = albedo * (1.0 - metal[:, None] * 0.75) * amb * ao[:, None]
                # lights
                for li in sc["lights"]:
                    lc = np.array(li["color"], np.float32) * float(li["intensity"])
                    if li["type"] == "directional":
                        Ld = -np.array(li["direction"], np.float32)
                        Ld = Ld / max(float(np.linalg.norm(Ld)), 1e-8)
                        L = np.broadcast_to(Ld[None, :], Ph.shape)
                        sh = _soft_shadow(c, Ph + N * 0.01, L) if r["shadows"] else np.ones(len(hh), np.float32)
                        atten = np.ones(len(hh), np.float32)
                    else:
                        to = np.array(li["position"], np.float32)[None, :] - Ph
                        dist = np.linalg.norm(to, axis=1)
                        L = to / np.maximum(dist[:, None], 1e-8)
                        atten = 1.0 / (1.0 + 0.12 * dist * dist)
                        sh = _soft_shadow(c, Ph + N * 0.02, L) if r["shadows"] else np.ones(len(hh), np.float32)
                    ndl = np.clip(np.sum(N * L, axis=1), 0.0, 1.0)
                    lit = _ggx(N, V, L, albedo, rough, metal, coat) * (sh * atten)[:, None]
                    colr = colr + lit * lc[None, :] * (ndl > 0)[:, None]
                # reflections (one bounce) for smooth/metallic materials
                if r["reflections"]:
                    refl_mask = (metal > 0.25) | (rough < 0.28) | (coat > 0.3)
                    ri = np.nonzero(refl_mask)[0]
                    if ri.size:
                        Rd = Di[hh[ri]] - 2.0 * np.sum(Di[hh[ri]] * N[ri], axis=1, keepdims=True) * N[ri]
                        Rd = Rd / np.maximum(np.linalg.norm(Rd, axis=1, keepdims=True), 1e-8)
                        t2, hit2 = _march(c, Ph[ri] + N[ri] * 0.02, Rd.astype(np.float32), max(32, r["steps"] // 2), r["max_dist"])
                        rc = _sky(env, Rd.astype(np.float32))
                        h2 = np.nonzero(hit2)[0]
                        if h2.size:
                            P2 = Ph[ri][h2] + Rd[h2] * t2[h2, None]
                            N2 = _normal(c, P2)
                            mid2, _ = c.material_of(P2)
                            a2, ro2, me2, em2, _, _ = _surface_material(c, P2, mid2)
                            L2 = np.array(env["sun_dir"], np.float32)
                            L2 = L2 / max(float(np.linalg.norm(L2)), 1e-8)
                            ndl2 = np.clip(N2 @ L2, 0.0, 1.0)
                            rc[h2] = a2 * (0.25 + 0.75 * ndl2[:, None]) + em2
                        ndv = np.clip(np.sum(N[ri] * V[ri], axis=1), 0.0, 1.0)
                        fres = 0.04 + (1.0 - 0.04) * np.power(1.0 - ndv, 5.0)
                        k_refl = np.clip(fres * (1.0 - rough[ri] * 0.85) + metal[ri] * (1.0 - rough[ri] * 0.4), 0.0, 1.0)
                        colr[ri] = colr[ri] + rc * k_refl[:, None] * ao[ri][:, None]
                colr = colr + emis
                # fog
                fd = float(env["fog_density"])
                if fd > 0:
                    f = (1.0 - np.exp(-t[hh] * fd))[:, None]
                    colr = colr * (1.0 - f) + np.array(env["fog_color"], np.float32)[None, :] * f
                out[hh] = np.clip(colr, 0.0, 40.0)
            col[sl] = out
            hit_m[sl] = hit
            depth_m[sl] = np.where(hit, t, 0.0)
        rgb_acc += col
        hit_acc += hit_m.astype(np.float32)
        depth_acc += depth_m
    rgb = rgb_acc / float(n_samples)
    hit_frac = (hit_acc / float(n_samples)).reshape(H, W)
    depth = (depth_acc / float(n_samples)).reshape(H, W)

    # ------------------------------------------------------------------ post
    exp = float(env["exposure"])
    img = rgb * exp
    # ACES filmic
    a, b, cc, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    img = np.clip((img * (a * img + b)) / (img * (cc * img + d) + e), 0.0, 1.0)
    img = np.where(img <= 0.0031308, img * 12.92, 1.055 * np.power(np.maximum(img, 1e-8), 1.0 / 2.4) - 0.055)
    img = img.reshape(H, W, 3)
    sat = float(r["saturation"])
    if sat != 1.0:
        lum = (0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2])[..., None]
        img = np.clip(lum + (img - lum) * sat, 0.0, 1.0)
    vig = float(r["vignette"])
    if vig > 0:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        nx = (xx / W - 0.5) * 2.0
        ny = (yy / H - 0.5) * 2.0
        dist = np.sqrt(nx * nx + ny * ny) / math.sqrt(2.0)
        img = img * (1.0 - vig * np.clip((dist - 0.45) / 0.55, 0.0, 1.0) ** 1.6)[..., None]
    gr = float(r["grain"])
    if gr > 0:
        rng2 = np.random.default_rng(1234 + int(seed))
        img = np.clip(img + rng2.normal(0.0, gr, (H, W, 1)).astype(np.float32), 0.0, 1.0)
    img = np.clip(img, 0.0, 1.0).astype(np.float32)
    pil = Image.fromarray((img * 255.0 + 0.5).astype(np.uint8), mode="RGB")

    lum = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    gx = np.abs(np.diff(lum, axis=1)).mean()
    gy = np.abs(np.diff(lum, axis=0)).mean()
    sat_m = float((img.max(-1) - img.min(-1)).mean())
    diag = {
        "width": W, "height": H, "aa": aa, "steps": int(r["steps"]), "objects": len(c.objs),
        "materials": len(c.mats), "lights": len(sc["lights"]),
        "hit_fraction": round(float((hit_frac > 0.5).mean()), 4),
        "mean_luminance": round(float(lum.mean()), 4), "std_luminance": round(float(lum.std()), 4),
        "mean_saturation": round(sat_m, 4), "edge_density": round(float(gx + gy), 4),
        "mean_depth_hit": round(float(depth[depth > 0].mean()) if (depth > 0).any() else 0.0, 3),
        "clipped_highlights_fraction": round(float((img.max(-1) > 0.995).mean()), 4),
        "render_seconds": round(time.time() - t0, 2),
        "ascii_preview": _ascii(img),
    }
    return pil, diag


def _ascii(rgb: np.ndarray, cols: int = 72) -> str:
    h, w = rgb.shape[:2]
    rows = max(4, int(cols * (h / w) * 0.5))
    im = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).resize((cols, rows), Image.BILINEAR)
    a = np.asarray(im, np.float32) / 255.0
    lum = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    chars = " .:-=+*#%@"
    return "\n".join("".join(chars[min(9, int(float(lum[y, x]) * 9.99))] for x in range(cols))
                     for y in range(rows))


def run_sdf_program(code: str, *, timeout: float = 30.0) -> tuple[dict[str, Any], list[str]]:
    """Execute a sandboxed program that assigns ``scene`` (SDF scene dict)."""
    try:
        return run_program_sandboxed(code, timeout=timeout, variable="scene")
    except SceneProgramError as exc:
        raise SdfError(str(exc)) from exc
