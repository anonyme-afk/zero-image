"""Software 3D renderer for the ZERO-IMAGE visual construction engine (numpy, CPU).

Pipeline: scene JSON → parametric meshes → world transforms → perspective projection with
near-plane clipping → z-buffered G-buffer (world pos, normal, uv, material, object id) →
shadow map (directional light) → planar water reflection pass → PBR-ish shading (Lambert +
Blinn-Phong/GGX-like specular, hemisphere ambient, point lights, fog, procedural textures) →
procedural sky with clouds and sun → water shading (wave normals, Fresnel, reflections, foam) →
tone mapping, bloom, vignette, grain → 8-bit raster image + diagnostics.

No SVG, no external service: every pixel is computed here.
"""

from __future__ import annotations

import math
import time as _time
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from zero_image.visual.mathutil import (
    color_to_linear_rgb,
    fbm2,
    lerp,
    linear_to_srgb,
    look_at,
    model_matrix,
    normalize,
    smoothstep,
    transform_normals,
    transform_vertices,
    value_noise2,
    vec3,
)
from zero_image.visual.meshgen import GENERATORS, Mesh

INF = 1e30


# =============================================================================== textures
def _texture_albedo(tex: str | None, base: np.ndarray, world: np.ndarray, uv: np.ndarray,
                    scale: float, tint: np.ndarray) -> np.ndarray:
    """Return textured linear albedo for a set of pixels (M,3)."""
    if not tex or tex == "none":
        return np.broadcast_to(base, world.shape).copy()
    x = world[:, 0] * scale
    y = world[:, 1] * scale
    z = world[:, 2] * scale
    u = uv[:, 0] * scale
    v = uv[:, 1] * scale
    if tex == "wood":
        grain = fbm2(x * 0.7 + y * 0.4, z * 0.35 + y * 0.2, 4, 3.1)
        rings = 0.5 + 0.5 * np.sin((z * 2.2 + grain * 3.0) * 2.0 + y * 1.5)
        fine = value_noise2(u * 3.0, v * 22.0, 1.7)
        k = 0.62 + 0.3 * rings + 0.14 * (fine - 0.5) + 0.18 * (grain - 0.5)
        col = base[None, :] * k[:, None]
        col *= np.array([1.05, 0.95, 0.85], np.float32)[None, :]
    elif tex == "planks":
        n = 7.0
        pid = np.floor(v * n)
        gap = np.abs((v * n) - np.round(v * n))
        dark = smoothstep(0.0, 0.06, gap)
        offset = np.sin(pid * 12.9898) * 0.5
        grain = fbm2(u * 2.0 + offset, v * 4.0 + offset, 3, 2.2)
        k = (0.72 + 0.28 * grain) * (0.55 + 0.45 * dark)
        col = base[None, :] * k[:, None]
    elif tex == "brick":
        row = np.floor(v * 8.0)
        uu = u * 4.0 + 0.5 * np.mod(row, 2.0)
        gx = np.abs(uu - np.round(uu))
        gy = np.abs(v * 8.0 - np.round(v * 8.0))
        mortar = np.minimum(smoothstep(0.0, 0.07, gx), smoothstep(0.0, 0.09, gy))
        n = fbm2(x * 3.0, y * 3.0, 3, 7.7)
        k = (0.65 + 0.35 * n) * (0.45 + 0.55 * mortar)
        col = base[None, :] * k[:, None]
        col = col * (1 - 0.4 * (1 - mortar)[:, None]) + np.array([0.55, 0.53, 0.5], np.float32)[None, :] * 0.4 * (1 - mortar)[:, None]
    elif tex == "stone":
        n = fbm2(x * 1.5, z * 1.5 + y, 4, 4.4)
        n2 = value_noise2(x * 9.0, z * 9.0, 1.1)
        k = 0.7 + 0.35 * n + 0.12 * (n2 - 0.5)
        col = base[None, :] * k[:, None]
    elif tex == "metal":
        brushed = value_noise2(u * 40.0, v * 2.0, 5.5)
        k = 0.86 + 0.22 * brushed
        col = base[None, :] * k[:, None]
    elif tex == "rust":
        n = fbm2(x * 2.5, z * 2.5 + y * 2.0, 4, 9.1)
        m = smoothstep(0.45, 0.75, n)
        rust = np.array([0.38, 0.16, 0.06], np.float32)[None, :] * (0.6 + 0.6 * n)[:, None]
        col = base[None, :] * (1 - m[:, None]) + rust * m[:, None]
    elif tex == "fabric":
        weave = 0.5 + 0.5 * np.sin(u * 28.0) * np.sin(v * 28.0)
        n = fbm2(u * 4.0, v * 4.0, 3, 6.6)
        k = 0.78 + 0.14 * weave + 0.18 * (n - 0.5)
        col = base[None, :] * k[:, None]
    elif tex == "rope":
        twist = 0.5 + 0.5 * np.sin((u * 6.0 + v * 16.0) * 3.14159)
        k = 0.6 + 0.45 * twist
        col = base[None, :] * k[:, None]
    elif tex == "terrain":
        n = fbm2(x * 0.35, z * 0.35, 5, 2.9)
        n2 = fbm2(x * 1.8, z * 1.8, 3, 5.2)
        k = 0.55 + 0.5 * n + 0.2 * (n2 - 0.5)
        col = base[None, :] * k[:, None]
        green = np.array([0.10, 0.22, 0.07], np.float32)[None, :]
        dry = np.array([0.32, 0.28, 0.16], np.float32)[None, :]
        col = col * (0.75 + 0.25 * n[:, None]) + (green * (1 - n2[:, None]) + dry * n2[:, None]) * 0.25
    elif tex == "mottle":
        # organic mottling: brightness variation + warm streaks (fruit skin, foliage, marble, ...)
        n = fbm2(x * 1.7 + 3.0, y * 1.7 + z * 1.3, 4, 3.7)
        n2 = fbm2(x * 0.8 + 1.0, z * 0.8 + y * 0.6, 3, 8.3)
        streaks = 0.5 + 0.5 * np.sin((x * 2.2 + z * 1.4) * 2.0 + n * 4.0)
        k = 0.80 + 0.30 * n + 0.10 * (streaks - 0.5)
        col = base[None, :] * k[:, None]
        warm = np.stack([base[0] * 1.15 + 0.10, base[1] * 2.2 + 0.22, base[2] * 1.4 + 0.03], axis=-1).astype(np.float32)
        m = smoothstep(0.42, 0.74, n2)[:, None]
        col = col * (1.0 - 0.55 * m) + warm[None, :] * (0.55 * m)
    else:  # generic noise
        n = fbm2(x * 1.5, y * 1.5 + z, 3, 1.3)
        k = 0.78 + 0.3 * (n - 0.5)
        col = base[None, :] * k[:, None]
    return np.clip(col * tint[None, :], 0.0, 10.0).astype(np.float32)


# ================================================================================ sky
def _sky_color(ray: np.ndarray, env: dict[str, Any], sun_dir: np.ndarray) -> np.ndarray:
    """ray (...,3) normalised directions → linear RGB (...,3)."""
    shape = ray.shape[:-1]
    r = np.asarray(ray, dtype=np.float32).reshape(-1, 3)
    sky = env["sky"]
    zen = color_to_linear_rgb(sky["zenith"])
    hor = color_to_linear_rgb(sky["horizon"])
    gnd = color_to_linear_rgb(sky["ground"])
    sunc = color_to_linear_rgb(sky["sun_color"])
    y = r[:, 1]
    t_up = smoothstep(0.0, 0.34, np.clip(y, 0, 1))[:, None]
    col = hor[None, :] * (1 - t_up) + zen[None, :] * t_up
    down = np.clip(-y / 0.35, 0, 1)[:, None]
    col = col * (1 - down) + gnd[None, :] * down
    cosang = np.clip(r @ sun_dir, -1.0, 1.0)
    sun_size = float(sky.get("sun_size", 0.03))
    disc = smoothstep(math.cos(sun_size * 1.6), math.cos(sun_size * 0.6), cosang)
    glow = np.power(np.clip(cosang, 0, 1), 60.0) * float(sky.get("sun_glow", 0.55))
    halo = np.power(np.clip(cosang, 0, 1), 8.0) * 0.18 * float(sky.get("sun_glow", 0.55))
    col = col + sunc[None, :] * (disc * 6.0 + glow * 1.2 + halo)[:, None]
    cover = float(sky.get("cloud_cover", 0.35))
    if cover > 0.001:
        yy = np.clip(y, 0.03, 1.0)
        cx = r[:, 0] / (yy + 0.12) * 0.55 * float(sky.get("cloud_scale", 1.0))
        cz = r[:, 2] / (yy + 0.12) * 0.55 * float(sky.get("cloud_scale", 1.0))
        seed = float(sky.get("cloud_seed", 1.0))
        n = fbm2(cx + seed * 3.1, cz + seed * 1.7, 5, seed, 0.55)
        n = np.clip((n - 0.5) * 2.4 + 0.5, 0, 1)
        alpha = smoothstep(1.0 - cover, 1.0 - cover + 0.28, n) * smoothstep(0.0, 0.08, y)
        cl = color_to_linear_rgb(sky.get("cloud_color", [1, 1, 1]))
        cd = color_to_linear_rgb(sky.get("cloud_dark", [0.45, 0.48, 0.55]))
        lit = np.clip(0.15 + 0.9 * np.clip(cosang, 0, 1) + 0.5 * (n - 0.5), 0, 1)
        ccol = cd[None, :] * (1 - lit[:, None]) + cl[None, :] * lit[:, None]
        ccol = ccol + sunc[None, :] * (np.power(np.clip(cosang, 0, 1), 6.0) * 0.35)[:, None]
        col = col * (1 - alpha[:, None]) + ccol * alpha[:, None]
    col = np.clip(col, 0.0, 50.0).astype(np.float32)
    return col.reshape(*shape, 3) if shape else col.reshape(3)


# ============================================================================== water waves
_WAVES = [
    (0.18, 0.55, 1.00, 0.0, 1.00),
    (-0.55, 0.28, 1.63, 1.3, 1.12),
    (0.85, 0.13, 2.55, 2.1, 1.28),
    (-1.15, 0.055, 3.90, 4.2, 1.45),
    (0.45, 0.03, 5.8, 0.7, 1.6),
]


def wave_height(x: np.ndarray, z: np.ndarray, t: float, water: dict[str, Any]) -> np.ndarray:
    H = float(water["wave_height"])
    L = float(water["wave_length"])
    spd = float(water["wave_speed"])
    seed = float(water.get("seed", 1.0))
    k0 = 2 * math.pi / L
    h = np.zeros(np.broadcast(x, z).shape, dtype=np.float32)
    for ang, amp, freq, phase, sm in _WAVES:
        k = k0 * freq
        ph = k * (math.cos(ang) * x + math.sin(ang) * z) - t * spd * sm * math.sqrt(9.8 * k) * 0.5 + phase + seed * 1.37
        h = h + H * amp * np.sin(ph)
    return h


def wave_normal(x: np.ndarray, z: np.ndarray, t: float, water: dict[str, Any], eps: float = 0.06) -> np.ndarray:
    hx = (wave_height(x + eps, z, t, water) - wave_height(x - eps, z, t, water)) / (2 * eps)
    hz = (wave_height(x, z + eps, t, water) - wave_height(x, z - eps, t, water)) / (2 * eps)
    n = np.stack([-hx, np.ones_like(hx), -hz], axis=-1)
    return normalize(n)


# ============================================================================ geometry
@dataclass
class BuiltScene:
    scene: dict[str, Any]
    vertices: list[np.ndarray]
    faces: list[np.ndarray]
    normals: list[np.ndarray]
    uvs: list[np.ndarray]
    mat_ids: list[np.ndarray]  # per-object int
    obj_ids: list[np.ndarray]  # per-object int (>=1), water = 0
    obj_index: dict[str, int]
    material_names: list[str]
    water_vertices: np.ndarray | None
    water_faces: np.ndarray | None
    water_obj_id: int
    stats: dict[str, Any]


def build_geometry(scene: dict[str, Any], t: float = 0.0) -> BuiltScene:
    mat_names = list(scene["materials"].keys())
    mat_index = {n: i for i, n in enumerate(mat_names)}
    verts_l, faces_l, norms_l, uvs_l, mats_l, objs_l = [], [], [], [], [], []
    obj_index: dict[str, int] = {}
    total_tris = 0
    for oi, obj in enumerate(scene["objects"]):
        gen = GENERATORS[obj["type"]]
        try:
            mesh: Mesh = gen(**obj.get("params", {}))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"object {obj['id']!r}: cannot build '{obj['type']}' with given params: {exc}") from exc
        M = model_matrix(obj.get("position", [0, 0, 0]), obj.get("rotation", [0, 0, 0]), obj.get("scale", [1, 1, 1]))
        V = transform_vertices(mesh.vertices, M)
        N = transform_normals(mesh.normals, M)
        if obj["type"] == "plane" and abs(obj.get("scale", [1, 1, 1])[1] - 1.0) < 1e-9:
            N = transform_normals(np.tile(np.array([[0, 1, 0]], np.float32), (len(V), 1)), M)
        oid = oi + 1
        obj_index[obj["id"]] = oid
        verts_l.append(V); faces_l.append(mesh.faces); norms_l.append(N); uvs_l.append(mesh.uvs)
        mats_l.append(np.full(len(mesh.faces), mat_index[obj["material"]], dtype=np.int32))
        objs_l.append(np.full(len(mesh.faces), oid, dtype=np.int32))
        total_tris += len(mesh.faces)

    water = scene.get("water", {})
    wv = wf = None
    if water.get("enabled"):
        nx, nz = water["resolution"]
        w, d = water["size"]
        cx, cz = water["center"]
        xs = np.linspace(cx - w / 2, cx + w / 2, int(nx) + 1)
        zs = np.linspace(cz - d / 2, cz + d / 2, int(nz) + 1)
        X, Z = np.meshgrid(xs, zs)
        Y = wave_height(X, Z, t, water) + float(water["level"])
        wv = np.stack([X, Y, Z], axis=-1).reshape(-1, 3).astype(np.float32)
        wf = []
        for iz in range(int(nz)):
            for ix in range(int(nx)):
                a = iz * (int(nx) + 1) + ix
                b = a + int(nx) + 1
                wf.append((a, a + 1, b))
                wf.append((a + 1, b + 1, b))
        wf = np.asarray(wf, dtype=np.int32)
        total_tris += len(wf)
    return BuiltScene(scene, verts_l, faces_l, norms_l, uvs_l, mats_l, objs_l, obj_index, mat_names, wv, wf, 0,
                      {"objects": len(scene["objects"]), "triangles": int(total_tris)})


# ============================================================================= rasterizer
def _clip_polygon_near(cam: np.ndarray, attrs: np.ndarray, near: float):
    """Sutherland-Hodgman clip of a convex polygon in camera space against cz >= near.

    cam: (N,3) camera-space vertices (cx, cy, cz); attrs: (N,D) per-vertex attributes
    interpolated linearly in camera space.  Returns (cam, attrs) or (None, None).
    """
    out_c, out_a = [], []
    n = len(cam)
    for i in range(n):
        a, b = i, (i + 1) % n
        za, zb = float(cam[a, 2]), float(cam[b, 2])
        ina, inb = za >= near, zb >= near
        if ina:
            out_c.append(cam[a]); out_a.append(attrs[a])
        if ina != inb:
            t = (near - za) / (zb - za)
            out_c.append(cam[a] + t * (cam[b] - cam[a]))
            out_a.append(attrs[a] + t * (attrs[b] - attrs[a]))
    if len(out_c) < 3:
        return None, None
    return np.asarray(out_c, np.float32), np.asarray(out_a, np.float32)


def rasterize_gbuffer(bs: BuiltScene, cam: dict[str, Any], W: int, H: int, *, mirror_level: float | None = None,
                      skip_water: bool = True):
    """Main G-buffer pass.  Returns dict of arrays (depth, feat(8: pos3+normal3+uv2), mat, obj)."""
    pos = vec3(cam["position"])
    right, up, fwd = look_at(cam["position"], cam["target"], cam["up"])
    aspect = W / H
    tf = math.tan(math.radians(cam["fov"]) / 2.0)
    near, far = float(cam["near"]), float(cam["far"])
    depth = np.full((H, W), INF, np.float32)
    feat = np.zeros((H, W, 8), np.float32)
    matb = np.full((H, W), -1, np.int16)
    objb = np.full((H, W), -1, np.int16)

    def to_camera(V):
        rel = V - pos[None, :]
        return np.stack([rel @ right, rel @ up, rel @ fwd], axis=1)  # cx, cy, cz

    def project_cam(C):
        cz = np.maximum(C[:, 2], 1e-6)
        sx = (C[:, 0] / (cz * tf * aspect) * 0.5 + 0.5) * W
        sy = (1.0 - (C[:, 1] / (cz * tf) * 0.5 + 0.5)) * H
        return np.stack([sx, sy, C[:, 2]], axis=1)

    items = list(zip(bs.vertices, bs.faces, bs.normals, bs.uvs, bs.mat_ids, bs.obj_ids))
    if not skip_water and bs.water_vertices is not None:
        wn = np.zeros_like(bs.water_vertices)
        wn[:, 1] = 1.0
        wuv = np.stack([bs.water_vertices[:, 0], bs.water_vertices[:, 2]], axis=1)
        items.append((bs.water_vertices, bs.water_faces, wn, wuv, np.full(len(bs.water_faces), 0, np.int32),
                      np.zeros(len(bs.water_faces), np.int32)))

    for V0, F, N0, UV0, MAT, OBJ in items:
        V = V0.copy(); N = N0.copy()
        if mirror_level is not None:
            V[:, 1] = 2.0 * mirror_level - V[:, 1]
            N[:, 1] = -N[:, 1]
        C = to_camera(V)
        tri_cz = C[F][:, :, 2]
        idxs = np.nonzero((tri_cz >= near).any(axis=1))[0]
        for fi in idxs:
            tri = F[fi]
            cam_tri = C[tri]
            attrs = np.concatenate([V[tri], N[tri], UV0[tri]], axis=1)  # (3,8)
            if (cam_tri[:, 2] < near).any():
                cam_tri, attrs = _clip_polygon_near(cam_tri, attrs, near)
                if cam_tri is None:
                    continue
            P = project_cam(cam_tri)
            n_poly = len(P)
            for k in range(1, n_poly - 1):
                tv = P[[0, k, k + 1]]
                ff = attrs[[0, k, k + 1]]
                sx, sy, cz = tv[:, 0], tv[:, 1], tv[:, 2]
                x0 = max(0, int(math.floor(sx.min()))); x1 = min(W - 1, int(math.ceil(sx.max())))
                y0 = max(0, int(math.floor(sy.min()))); y1 = min(H - 1, int(math.ceil(sy.max())))
                if x1 < x0 or y1 < y0:
                    continue
                den = (sy[1] - sy[2]) * (sx[0] - sx[2]) + (sx[2] - sx[1]) * (sy[0] - sy[2])
                if abs(den) < 1e-9:
                    continue
                px = np.arange(x0, x1 + 1, dtype=np.float32)[None, :] + 0.5
                py = np.arange(y0, y1 + 1, dtype=np.float32)[:, None] + 0.5
                w0 = ((sy[1] - sy[2]) * (px - sx[2]) + (sx[2] - sx[1]) * (py - sy[2])) / den
                w1 = ((sy[2] - sy[0]) * (px - sx[2]) + (sx[0] - sx[2]) * (py - sy[2])) / den
                w2 = 1.0 - w0 - w1
                inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
                if not inside.any():
                    continue
                invz = w0 / cz[0] + w1 / cz[1] + w2 / cz[2]
                z = 1.0 / np.maximum(invz, 1e-9)
                sub_depth = depth[y0:y1 + 1, x0:x1 + 1]
                mask = inside & (z < sub_depth) & (z < far)
                if not mask.any():
                    continue
                b0 = (w0 / cz[0]) * z; b1 = (w1 / cz[1]) * z; b2 = (w2 / cz[2]) * z
                interp = b0[..., None] * ff[0][None, None, :] + b1[..., None] * ff[1][None, None, :] + b2[..., None] * ff[2][None, None, :]
                sub_depth[mask] = z[mask]
                feat[y0:y1 + 1, x0:x1 + 1][mask] = interp[mask]
                matb[y0:y1 + 1, x0:x1 + 1][mask] = MAT[fi]
                objb[y0:y1 + 1, x0:x1 + 1][mask] = OBJ[fi]
    return {"depth": depth, "feat": feat, "mat": matb, "obj": objb, "right": right, "up": up, "fwd": fwd,
            "aspect": aspect, "tf": tf}


def rasterize_shadowmap(bs: BuiltScene, light_dir: np.ndarray, size: int = 768):
    """Orthographic depth map from a directional light.  Returns (map, params) or None."""
    fwd = normalize(light_dir)
    up_ref = np.array([0, 1, 0], np.float32)
    if abs(float(np.dot(fwd, up_ref))) > 0.95:
        up_ref = np.array([0, 0, 1], np.float32)
    right = normalize(np.cross(fwd, up_ref))
    up = normalize(np.cross(right, fwd))
    allv = np.concatenate([v for v in bs.vertices], axis=0) if bs.vertices else np.zeros((1, 3), np.float32)
    lx = allv @ right; ly = allv @ up; lz = allv @ fwd
    pad = 0.05 * max(1e-3, float(np.ptp(lx) + np.ptp(ly)) / 2)
    minx, maxx = float(lx.min()) - pad, float(lx.max()) + pad
    miny, maxy = float(ly.min()) - pad, float(ly.max()) + pad
    minz, maxz = float(lz.min()), float(lz.max())
    sx = (maxx - minx); sy = (maxy - miny)
    if sx < 1e-4 or sy < 1e-4:
        return None
    smap = np.full((size, size), INF, np.float32)
    for V, F in zip(bs.vertices, bs.faces):
        u = (V @ right - minx) / sx * size
        v = (1.0 - (V @ up - miny) / sy) * size
        zz = V @ fwd
        for fi in range(len(F)):
            i0, i1, i2 = F[fi]
            x0, y0, z0 = u[i0], v[i0], zz[i0]
            x1, y1, z1 = u[i1], v[i1], zz[i1]
            x2, y2, z2 = u[i2], v[i2], zz[i2]
            bx0 = max(0, int(math.floor(min(x0, x1, x2)))); bx1 = min(size - 1, int(math.ceil(max(x0, x1, x2))))
            by0 = max(0, int(math.floor(min(y0, y1, y2)))); by1 = min(size - 1, int(math.ceil(max(y0, y1, y2))))
            if bx1 < bx0 or by1 < by0:
                continue
            den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(den) < 1e-9:
                continue
            px = np.arange(bx0, bx1 + 1, dtype=np.float32)[None, :] + 0.5
            py = np.arange(by0, by1 + 1, dtype=np.float32)[:, None] + 0.5
            w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / den
            w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / den
            w2 = 1 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not inside.any():
                continue
            z = w0 * z0 + w1 * z1 + w2 * z2
            sub = smap[by0:by1 + 1, bx0:bx1 + 1]
            m = inside & (z < sub)
            sub[m] = z[m]
    return smap, {"right": right, "up": up, "fwd": fwd, "minx": minx, "miny": miny, "sx": sx, "sy": sy,
                  "size": size, "range": max(1e-3, maxz - minz)}


def _shadow_factor(world: np.ndarray, smap_info, bias: float = 0.02) -> np.ndarray:
    smap, info = smap_info
    right, up, fwd = info["right"], info["up"], info["fwd"]
    size = info["size"]
    u = (world @ right - info["minx"]) / info["sx"] * size
    v = (1.0 - (world @ up - info["miny"]) / info["sy"]) * size
    z = world @ fwd - bias * info["range"]
    out = np.ones(len(world), np.float32)
    inside = (u >= 0) & (u < size - 1) & (v >= 0) & (v < size - 1)
    if not inside.any():
        return out
    ui = u[inside].astype(np.int32); vi = v[inside].astype(np.int32)
    lit = np.zeros(ui.shape, np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            sx = np.clip(ui + dx, 0, size - 1); sy = np.clip(vi + dy, 0, size - 1)
            lit += (z[inside] <= smap[sy, sx] + 1e-4).astype(np.float32)
    lit /= 9.0
    out[inside] = lit
    return out


# ============================================================================== shading
def _fresnel(f0: np.ndarray, cos_theta: np.ndarray) -> np.ndarray:
    f0 = np.asarray(f0, np.float32)
    c = np.clip(1.0 - np.asarray(cos_theta, np.float32), 0.0, 1.0)
    c = np.power(c, 5.0)
    if f0.ndim == 2 and c.ndim == 1:
        c = c[:, None]
    return f0 + (1.0 - f0) * c


def _shade_surfaces(gb: dict[str, Any], bs: BuiltScene, cam: dict[str, Any], W: int, H: int,
                    shadow_info, scene: dict[str, Any], mirror: bool = False) -> np.ndarray:
    """Shade all mesh pixels of the G-buffer.  Returns linear RGB (H,W,3) with sky where empty."""
    env = scene["environment"]
    lights = scene["lights"]
    cam_pos = vec3(cam["position"])
    right, up, fwd = gb["right"], gb["up"], gb["fwd"]
    tf, aspect = gb["tf"], gb["aspect"]
    xs = (np.arange(W, dtype=np.float32)[None, :] + 0.5) / W
    ys = (np.arange(H, dtype=np.float32)[:, None] + 0.5) / H
    ndc_x = (xs - 0.5) * 2.0 * tf * aspect
    ndc_y = (0.5 - ys) * 2.0 * tf
    rays = normalize(fwd[None, None, :] + ndc_x[..., None] * right[None, None, :] + ndc_y[..., None] * up[None, None, :])
    if mirror:
        rays = rays.copy(); rays[..., 1] *= -1.0
    sun_dir = np.array([0.0, 1.0, 0.0], np.float32)
    for li in lights:
        if li["type"] == "directional":
            sun_dir = normalize(-vec3(li["direction"]))
            break
    out = _sky_color(rays, env, sun_dir)

    mask = gb["obj"] > 0
    if not mask.any():
        return out
    P = gb["feat"][..., 0:3][mask]
    N = normalize(gb["feat"][..., 3:6][mask])
    UV = gb["feat"][..., 6:8][mask]
    mat_id = gb["mat"][mask]
    V = normalize(cam_pos[None, :] - P)
    flip = np.sum(N * V, axis=1, keepdims=True) < 0
    N = np.where(flip, -N, N)

    mats = scene["materials"]
    names = bs.material_names
    albedo = np.zeros((len(P), 3), np.float32)
    rough = np.zeros(len(P), np.float32)
    metal = np.zeros(len(P), np.float32)
    emis = np.zeros((len(P), 3), np.float32)
    opacity = np.ones(len(P), np.float32)
    bump = np.zeros(len(P), np.float32)
    for mi, mname in enumerate(names):
        sel = mat_id == mi
        if not sel.any():
            continue
        m = mats[mname]
        base = color_to_linear_rgb(m["albedo"])
        tint = color_to_linear_rgb(m.get("texture_tint", [1, 1, 1]))
        albedo[sel] = _texture_albedo(m.get("texture"), base, P[sel], UV[sel], float(m.get("texture_scale", 1.0)), tint)
        rough[sel] = m["roughness"]
        metal[sel] = m["metallic"]
        emis[sel] = color_to_linear_rgb(m["emission"]) * float(m["emission_strength"])
        opacity[sel] = m["opacity"]
        bump[sel] = float(m.get("bump", 0.0))

    if np.any(bump > 0):
        bx = value_noise2(P[:, 0] * 14.0, P[:, 1] * 14.0 + P[:, 2] * 14.0, 3.0) - 0.5
        by = value_noise2(P[:, 0] * 14.0 + 7.3, P[:, 2] * 14.0, 5.0) - 0.5
        N = normalize(N + np.stack([bx, by, bx * 0.5], axis=1) * (bump * 0.35)[:, None])

    # hemisphere ambient
    sky_col = color_to_linear_rgb(env["sky"]["horizon"]) * 0.55 + color_to_linear_rgb(env["sky"]["zenith"]) * 0.45
    gnd_col = color_to_linear_rgb(env["sky"]["ground"])
    hemi = 0.5 + 0.5 * N[:, 1:2]
    amb_col = (gnd_col[None, :] * (1 - hemi) + sky_col[None, :] * hemi) * float(env["ambient"])
    col = albedo * (1.0 - metal[:, None] * 0.85) * amb_col

    ndv = np.clip(np.sum(N * V, axis=1), 0.0, 1.0)
    f0 = lerp(np.full(3, 0.04, np.float32)[None, :], albedo, metal[:, None])
    diff_col = albedo * (1.0 - metal[:, None])

    for li in lights:
        lc = color_to_linear_rgb(li["color"]) * float(li["intensity"])
        if li["type"] == "directional":
            Ldir = normalize(-vec3(li["direction"]))
            L = np.broadcast_to(Ldir[None, :], P.shape)
            atten = np.ones(len(P), np.float32)
            shadow = _shadow_factor(P, shadow_info) if (shadow_info is not None and li.get("shadows", True)) else np.ones(len(P), np.float32)
        else:
            to = vec3(li["position"])[None, :] - P
            dist2 = np.sum(to * to, axis=1)
            L = normalize(to)
            atten = 1.0 / (1.0 + dist2 * 0.15) * (1.0 + 0.0)
            shadow = np.ones(len(P), np.float32)
        ndl = np.clip(np.sum(N * L, axis=1), 0.0, 1.0)
        diff = diff_col * (lc[None, :] * (ndl * shadow * atten)[:, None])
        col = col + diff
        Hh = normalize(L + V)
        ndh = np.clip(np.sum(N * Hh, axis=1), 0.0, 1.0)
        vdh = np.clip(np.sum(V * Hh, axis=1), 0.0, 1.0)
        a = np.clip(rough * rough, 0.02, 1.0)
        spec_pow = np.clip(2.0 / (a * a) - 2.0, 1.0, 4096.0)
        spec = np.power(ndh, spec_pow) * (spec_pow + 8.0) / (8.0 * math.pi)
        F = _fresnel(f0, vdh)
        spec_term = F * spec[:, None] * (lc[None, :] * (ndl * shadow * atten)[:, None])
        col = col + np.clip(spec_term, 0.0, 20.0)

    col = col + emis
    # fog
    fog_d = float(env.get("fog_density", 0.0))
    if fog_d > 0:
        dist = np.linalg.norm(P - cam_pos[None, :], axis=1)
        fogf = (1.0 - np.exp(-dist * fog_d))[:, None]
        fogc = color_to_linear_rgb(env.get("fog_color", [0.7, 0.8, 0.9]))
        col = col * (1 - fogf) + fogc[None, :] * fogf
    # transparency: blend with sky seen along the ray
    if np.any(opacity < 0.999):
        sky_behind = _sky_color(rays[mask], env, sun_dir)
        op = opacity[:, None]
        col = col * op + sky_behind * (1 - op)
    out[mask] = np.clip(col, 0.0, 60.0)
    return out


def _bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    H, W = img.shape[:2]
    x = np.clip(x, 0, W - 1.001); y = np.clip(y, 0, H - 1.001)
    x0 = x.astype(np.int32); y0 = y.astype(np.int32)
    fx = (x - x0)[..., None]; fy = (y - y0)[..., None]
    a = img[y0, x0]; b = img[y0, x0 + 1]; c = img[y0 + 1, x0]; d = img[y0 + 1, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def _shade_water(out: np.ndarray, gb: dict[str, Any], cam: dict[str, Any], W: int, H: int, scene: dict[str, Any],
                 reflection: np.ndarray | None, t: float) -> None:
    water = scene["water"]
    wm = gb["obj"] == 0
    if not wm.any():
        return
    P = gb["feat"][..., 0:3][wm]
    x, z = P[:, 0], P[:, 2]
    N = wave_normal(x, z, t, water)
    cam_pos = vec3(cam["position"])
    V = normalize(cam_pos[None, :] - P)
    # flip for double-sided
    flip = np.sum(N * V, axis=1, keepdims=True) < 0
    N = np.where(flip, -N, N)
    ndv = np.clip(np.sum(N * V, axis=1), 0.0, 1.0)
    h = wave_height(x, z, t, water)
    hn = np.clip(h / max(1e-4, float(water["wave_height"])), -1.5, 1.5)
    deep = color_to_linear_rgb(water["deep_color"])
    shallow = color_to_linear_rgb(water["shallow_color"])
    body = deep[None, :] * (1 - np.clip(0.5 + 0.5 * hn, 0, 1)[:, None]) + shallow[None, :] * np.clip(0.5 + 0.5 * hn, 0, 1)[:, None]
    # sky ambient reflection colour when no reflection pass
    env = scene["environment"]
    sun_dir = np.array([0.0, 1.0, 0.0], np.float32)
    for li in scene["lights"]:
        if li["type"] == "directional":
            sun_dir = normalize(-vec3(li["direction"]))
            break
    R = normalize(2.0 * np.sum(N * V, axis=1, keepdims=True) * N - V)
    sky_refl = _sky_color(R, env, sun_dir)
    f0w = 0.02
    F = _fresnel(np.full((len(P), 1), f0w, np.float32), ndv)
    refl_strength = float(water["reflection"])
    if reflection is not None:
        ys, xs = np.nonzero(wm)
        rh, rw = reflection.shape[:2]
        dist = np.linalg.norm(P - cam_pos[None, :], axis=1)
        # distort reflection lookup by wave normal, scaled with distance
        sx = (xs.astype(np.float32) + N[:, 0] * (60.0 + 0.6 * dist)) * (rw / W)
        sy = (ys.astype(np.float32) + N[:, 2] * (90.0 + 0.8 * dist)) * (rh / H)
        refl_col = _bilinear(reflection, sx, sy)
        refl_col = refl_col * 0.82 + sky_refl * 0.18
    else:
        refl_col = sky_refl
    col = body * (1.0 - F * refl_strength) + refl_col * (F * refl_strength)
    # sun specular glint
    for li in scene["lights"]:
        if li["type"] != "directional":
            continue
        lc = color_to_linear_rgb(li["color"]) * float(li["intensity"])
        L = normalize(-vec3(li["direction"]))
        Hh = normalize(L[None, :] + V)
        ndh = np.clip(np.sum(N * Hh, axis=1), 0.0, 1.0)
        a = max(0.02, float(water["roughness"]))
        pw = np.clip(2.0 / (a * a) - 2.0, 4.0, 6000.0)
        glint = np.power(ndh, pw) * (pw + 8.0) / (8.0 * math.pi) * 0.5
        ndl = np.clip(np.sum(N * L[None, :], axis=1), 0, 1)
        col = col + lc[None, :] * (glint * ndl)[:, None] * 2.2
    # foam on crests / steep slopes
    hx = (wave_height(x + 0.08, z, t, water) - wave_height(x - 0.08, z, t, water)) / 0.16
    hz = (wave_height(x, z + 0.08, t, water) - wave_height(x, z - 0.08, t, water)) / 0.16
    steep = np.sqrt(hx * hx + hz * hz)
    crest = smoothstep(0.55, 1.05, hn) * 0.7 + smoothstep(0.35, 0.8, steep) * 0.6
    foam_amt = np.clip(crest * float(water["foam"]) * 1.6, 0.0, 1.0)
    foam_c = color_to_linear_rgb(water["foam_color"])
    col = col * (1 - foam_amt[:, None]) + foam_c[None, :] * foam_amt[:, None]
    fog_d = float(env.get("fog_density", 0.0))
    if fog_d > 0:
        dist = np.linalg.norm(P - cam_pos[None, :], axis=1)
        fogf = (1.0 - np.exp(-dist * fog_d))[:, None]
        fogc = color_to_linear_rgb(env.get("fog_color", [0.7, 0.8, 0.9]))
        col = col * (1 - fogf) + fogc[None, :] * fogf
    out[wm] = np.clip(col, 0.0, 60.0)


# ================================================================================== post
def _blur_image(img: np.ndarray, sigma: float) -> np.ndarray:
    """Separable gaussian blur (numpy) for (H,W) or (H,W,C)."""
    r = max(1, int(sigma * 3))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-(x * x) / (2 * sigma * sigma)); k /= k.sum()
    out = img.astype(np.float32)
    pad = np.pad(out, [(r, r), (0, 0)] + [(0, 0)] * (out.ndim - 2), mode="edge")
    acc = np.zeros_like(out)
    for i, w in enumerate(k):
        acc += w * pad[i:i + out.shape[0]]
    out = acc
    pad = np.pad(out, [(0, 0), (r, r)] + [(0, 0)] * (out.ndim - 2), mode="edge")
    acc = np.zeros_like(out)
    for i, w in enumerate(k):
        acc += w * pad[:, i:i + out.shape[1]]
    return acc


def _aces(x: np.ndarray) -> np.ndarray:
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def _post_process(lin: np.ndarray, scene: dict[str, Any], W: int, H: int) -> np.ndarray:
    post = scene["post"]
    env = scene["environment"]
    img = lin * float(env.get("exposure", 1.0))
    # bloom
    bloom_amt = float(post.get("bloom", 0.0))
    if bloom_amt > 0:
        th = float(post.get("bloom_threshold", 0.8))
        lum = img.max(axis=-1, keepdims=True)
        bright = np.clip((lum - th) / max(1e-4, 1 - th), 0, 1) * img
        sig = max(1.5, W / 160.0)
        glow = _blur_image(bright, sig) * 0.6 + _blur_image(bright, sig * 3.0) * 0.4
        img = img + glow * bloom_amt * 2.0
    # tonemap + sRGB
    img = _aces(img)
    img = linear_to_srgb(img)
    # saturation / contrast
    sat = float(post.get("saturation", 1.0))
    if sat != 1.0:
        lum = (0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2])[..., None]
        img = np.clip(lum + (img - lum) * sat, 0, 1)
    con = float(post.get("contrast", 1.0))
    if con != 1.0:
        img = np.clip((img - 0.5) * con + 0.5, 0, 1)
    sh = float(post.get("sharpen", 0.0))
    if sh > 0:
        blur = _blur_image(img, 1.2)
        img = np.clip(img + (img - blur) * sh, 0, 1)
    vig = float(post.get("vignette", 0.0))
    if vig > 0:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        nx = (xx / W - 0.5) * 2; ny = (yy / H - 0.5) * 2
        d = np.sqrt(nx * nx + ny * ny) / math.sqrt(2.0)
        img = img * (1.0 - vig * np.clip((d - 0.45) / 0.55, 0, 1) ** 1.5)[..., None]
    gr = float(post.get("grain", 0.0))
    if gr > 0:
        rng = np.random.default_rng(1234)
        n = rng.normal(0, 1, (H, W)).astype(np.float32)
        img = np.clip(img + n[..., None] * gr, 0, 1)
    return np.clip(img, 0, 1).astype(np.float32)


# ================================================================================ public
@dataclass
class RenderResult:
    image: Image.Image
    diagnostics: dict[str, Any]
    elapsed: float


def render_scene(scene: dict[str, Any], *, width: int | None = None, height: int | None = None,
                 time_s: float = 0.0, reflection: bool = True, shadow_size: int = 768) -> RenderResult:
    t0 = _time.time()
    W = int(width or scene["render"]["width"])
    H = int(height or scene["render"]["height"])
    bs = build_geometry(scene, t=time_s)
    cam = scene["camera"]
    water = scene.get("water", {})
    gb = rasterize_gbuffer(bs, cam, W, H, skip_water=not water.get("enabled"))
    # shadow map from first shadowed directional light
    shadow_info = None
    for li in scene["lights"]:
        if li["type"] == "directional" and li.get("shadows", True):
            shadow_info = rasterize_shadowmap(bs, vec3(li["direction"]), size=shadow_size)
            break
    img = _shade_surfaces(gb, bs, cam, W, H, shadow_info, scene, mirror=False)

    if water.get("enabled"):
        reflection_img = None
        if reflection and float(water.get("reflection", 0)) > 0.01:
            rw, rh = max(64, W // 2), max(64, H // 2)
            rgb = rasterize_gbuffer(bs, cam, rw, rh, mirror_level=float(water["level"]), skip_water=True)
            reflection_img = _shade_surfaces(rgb, bs, cam, rw, rh, shadow_info, scene, mirror=True)
        _shade_water(img, gb, cam, W, H, scene, reflection_img, time_s)
    final = _post_process(img, scene, W, H)
    diag = _diagnostics(final, gb, bs, scene, W, H, _time.time() - t0)
    diag["scene_stats"] = bs.stats
    diag["resolution"] = [W, H]
    pil = Image.fromarray((final * 255.0 + 0.5).astype(np.uint8), mode="RGB")
    return RenderResult(image=pil, diagnostics=diag, elapsed=_time.time() - t0)


def _diagnostics(final: np.ndarray, gb: dict[str, Any], bs: BuiltScene, scene: dict[str, Any], W: int, H: int,
                 elapsed: float) -> dict[str, Any]:
    lum = 0.2126 * final[..., 0] + 0.7152 * final[..., 1] + 0.0722 * final[..., 2]
    # edge density (simple sobel magnitude)
    gx = np.abs(np.diff(lum, axis=1)).mean()
    gy = np.abs(np.diff(lum, axis=0)).mean()
    edge_density = float((gx + gy) * 2.0)
    sat = float((final.max(-1) - final.min(-1)).mean())
    objb = gb["obj"]
    stats = []
    visible_total = 0
    warnings: list[str] = []
    for name, oid in bs.obj_index.items():
        m = objb == oid
        cnt = int(m.sum())
        visible_total += cnt
        entry = {"id": name, "visible_pixels": cnt, "coverage": round(cnt / (W * H), 4)}
        if cnt > 0:
            ys, xs = np.nonzero(m)
            entry["bbox"] = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
            entry["mean_depth"] = round(float(gb["depth"][m].mean()), 3)
            entry["mean_luminance"] = round(float(lum[m].mean()), 3)
        else:
            entry["bbox"] = None
            warnings.append(f"object '{name}' is not visible in the frame (occluded, out of view, or too small)")
        stats.append(entry)
    water_pixels = int((objb == 0).sum())
    background = int((objb < 0).sum())
    if visible_total == 0 and water_pixels == 0:
        warnings.append("no geometry is visible: the image contains only the sky")
    if float(lum.std()) < 0.03:
        warnings.append("image has very low contrast (std of luminance < 0.03)")
    if float(lum.mean()) < 0.08:
        warnings.append("image is very dark (mean luminance < 0.08)")
    if float(lum.mean()) > 0.92:
        warnings.append("image is very bright / possibly overexposed")
    if edge_density < 0.01:
        warnings.append("very low edge density: the image may look flat")
    if (final.max(-1) > 0.995).mean() > 0.15:
        warnings.append("more than 15% of pixels are clipped highlights")
    return {
        "mean_luminance": round(float(lum.mean()), 4), "std_luminance": round(float(lum.std()), 4),
        "edge_density": round(edge_density, 4), "mean_saturation": round(sat, 4),
        "clipped_highlights_fraction": round(float((final.max(-1) > 0.995).mean()), 4),
        "background_fraction": round(background / (W * H), 4),
        "water_fraction": round(water_pixels / (W * H), 4),
        "objects": stats, "warnings": warnings, "render_seconds": round(elapsed, 2),
        "lights": len(scene["lights"]), "materials": len(scene["materials"]),
    }
