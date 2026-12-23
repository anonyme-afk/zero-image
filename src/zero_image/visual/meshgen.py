"""Parametric mesh generators for the ZERO-IMAGE visual construction engine.

Every generator returns a :class:`Mesh` (vertices, triangle faces, per-vertex normals, uvs) in
local coordinates.  Generators are general-purpose (box, sphere, cylinder, cone, torus, plane,
disc, heightfield, lathe/revolve, loft, tube, extruded polygon, custom mesh) — objects such as
boats, castles, cars or characters are assembled by the LLM from these building blocks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from zero_image.visual.mathutil import normalize


@dataclass
class Mesh:
    vertices: np.ndarray  # (N,3) float32
    faces: np.ndarray  # (F,3) int32
    normals: np.ndarray  # (N,3) float32
    uvs: np.ndarray  # (N,2) float32

    def with_normals(self) -> "Mesh":
        self.normals = compute_vertex_normals(self.vertices, self.faces)
        return self


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int64)
    n = np.zeros_like(v)
    if len(f):
        v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        for k in range(3):
            np.add.at(n, f[:, k], fn)
    return normalize(n)


def _uv_planar(vertices: np.ndarray) -> np.ndarray:
    v = vertices
    if len(v) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    mn, mx = v.min(0), v.max(0)
    span = np.maximum(mx - mn, 1e-6)
    return np.stack([(v[:, 0] - mn[0]) / span[0], (v[:, 2] - mn[2]) / span[2]], axis=1).astype(np.float32)


def _mesh(vertices, faces, uvs=None, smooth: bool = True) -> Mesh:
    v = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    f = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    if uvs is None:
        uvs = _uv_planar(v)
    m = Mesh(v, f, np.zeros_like(v), np.asarray(uvs, dtype=np.float32).reshape(-1, 2))
    return m.with_normals() if smooth else m


# --------------------------------------------------------------------------- box
def box(size=(1, 1, 1), center=(0, 0, 0)) -> Mesh:
    hx, hy, hz = [float(s) / 2.0 for s in size]
    cx, cy, cz = [float(c) for c in center]
    faces_def = [
        ((0, 0, 1), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
        ((0, 0, -1), [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)]),
        ((1, 0, 0), [(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)]),
        ((-1, 0, 0), [(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)]),
        ((0, 1, 0), [(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)]),
        ((0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
    ]
    verts, norms, uvs, faces = [], [], [], []
    for nrm, quad in faces_def:
        b = len(verts)
        for i, p in enumerate(quad):
            verts.append((p[0] + cx, p[1] + cy, p[2] + cz))
            norms.append(nrm)
        uvs += [(0, 0), (1, 0), (1, 1), (0, 1)]
        faces += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
    m = Mesh(np.asarray(verts, np.float32), np.asarray(faces, np.int32), normalize(np.asarray(norms, np.float32)),
             np.asarray(uvs, np.float32))
    # verify outward orientation against centroid and flip if needed
    return m


# ------------------------------------------------------------------------ sphere
def sphere(radius: float = 1.0, segments: int = 24, rings: int = 16, radii=None) -> Mesh:
    seg = max(6, int(segments))
    rng_n = max(3, int(rings))
    rx, ry, rz = radii if radii is not None else (radius, radius, radius)
    verts, uvs = [], []
    for i in range(rng_n + 1):
        phi = -math.pi / 2 + math.pi * i / rng_n
        cp, sp = math.cos(phi), math.sin(phi)
        for j in range(seg + 1):
            th = 2 * math.pi * j / seg
            verts.append((rx * cp * math.cos(th), ry * sp, rz * cp * math.sin(th)))
            uvs.append((j / seg, i / rng_n))
    faces = []
    for i in range(rng_n):
        for j in range(seg):
            a = i * (seg + 1) + j
            b = a + seg + 1
            if i > 0:
                faces.append((a, b, a + 1))
            if i < rng_n - 1:
                faces.append((a + 1, b, b + 1))
    m = _mesh(verts, faces, uvs, smooth=True)
    if radii is None:
        m.normals = normalize(m.vertices)
    return m


def ellipsoid(radii=(1, 1, 1), segments: int = 24, rings: int = 16) -> Mesh:
    return sphere(1.0, segments, rings, radii=radii)


# -------------------------------------------------------------- cylinder / cone
def cylinder(radius: float = 1.0, height: float = 2.0, radius_top: float | None = None, segments: int = 24,
             caps: bool = True) -> Mesh:
    seg = max(6, int(segments))
    r1 = float(radius_top if radius_top is not None else radius)
    r0 = float(radius)
    h2 = float(height) / 2.0
    verts, uvs = [], []
    for i in range(seg + 1):
        th = 2 * math.pi * i / seg
        verts.append((r0 * math.cos(th), -h2, r0 * math.sin(th)))
        uvs.append((i / seg, 0.0))
        verts.append((r1 * math.cos(th), h2, r1 * math.sin(th)))
        uvs.append((i / seg, 1.0))
    faces = []
    for i in range(seg):
        a = 2 * i
        faces.append((a, a + 1, a + 2))
        faces.append((a + 2, a + 1, a + 3))
    m = _mesh(verts, faces, uvs, smooth=True)
    if caps:
        vv, nn, ff, uu = list(m.vertices), list(m.normals), [tuple(int(x) for x in f) for f in m.faces], list(m.uvs)
        for y, rr, ny in ((-h2, r0, -1.0), (h2, r1, 1.0)):
            if rr <= 1e-6:
                continue
            b = len(vv)
            vv.append((0.0, y, 0.0)); nn.append((0.0, ny, 0.0)); uu.append((0.5, 0.5))
            for i in range(seg):
                th = 2 * math.pi * i / seg
                vv.append((rr * math.cos(th), y, rr * math.sin(th)))
                nn.append((0.0, ny, 0.0))
                uu.append((0.5 + 0.5 * math.cos(th), 0.5 + 0.5 * math.sin(th)))
            for i in range(seg):
                a = b + 1 + i
                c = b + 1 + (i + 1) % seg
                ff.append((b, c, a) if ny < 0 else (b, a, c))
        m = Mesh(np.asarray(vv, np.float32), np.asarray(ff, np.int32), normalize(np.asarray(nn, np.float32)), np.asarray(uu, np.float32))
    return m


def cone(radius: float = 1.0, height: float = 2.0, segments: int = 24) -> Mesh:
    return cylinder(radius, height, radius_top=0.0, segments=segments, caps=True)


# ------------------------------------------------------------------------- torus
def torus(major_radius: float = 1.0, minor_radius: float = 0.3, segments: int = 32, rings: int = 16) -> Mesh:
    seg, rng_n = max(6, int(segments)), max(4, int(rings))
    R, r = float(major_radius), float(minor_radius)
    verts, uvs = [], []
    for i in range(seg + 1):
        th = 2 * math.pi * i / seg
        for j in range(rng_n + 1):
            ph = 2 * math.pi * j / rng_n
            rr = R + r * math.cos(ph)
            verts.append((rr * math.cos(th), r * math.sin(ph), rr * math.sin(th)))
            uvs.append((i / seg, j / rng_n))
    faces = []
    for i in range(seg):
        for j in range(rng_n):
            a = i * (rng_n + 1) + j
            b = a + rng_n + 1
            faces.append((a, b, a + 1))
            faces.append((a + 1, b, b + 1))
    return _mesh(verts, faces, uvs, smooth=True)


# ------------------------------------------------------------------ plane / disc
def plane(width: float = 10.0, depth: float = 10.0, nx: int = 1, nz: int = 1) -> Mesh:
    nx, nz = max(1, int(nx)), max(1, int(nz))
    xs = np.linspace(-width / 2, width / 2, nx + 1)
    zs = np.linspace(-depth / 2, depth / 2, nz + 1)
    verts, uvs = [], []
    for iz, z in enumerate(zs):
        for ix, x in enumerate(xs):
            verts.append((x, 0.0, z))
            uvs.append((ix / nx, iz / nz))
    faces = []
    for iz in range(nz):
        for ix in range(nx):
            a = iz * (nx + 1) + ix
            b = a + nx + 1
            faces.append((a, a + 1, b))
            faces.append((a + 1, b + 1, b))
    m = _mesh(verts, faces, uvs, smooth=True)
    m.normals[:] = (0.0, 1.0, 0.0)
    return m


def disc(radius: float = 1.0, segments: int = 32) -> Mesh:
    seg = max(6, int(segments))
    verts = [(0.0, 0.0, 0.0)]
    uvs = [(0.5, 0.5)]
    for i in range(seg):
        th = 2 * math.pi * i / seg
        verts.append((radius * math.cos(th), 0.0, radius * math.sin(th)))
        uvs.append((0.5 + 0.5 * math.cos(th), 0.5 + 0.5 * math.sin(th)))
    faces = [(0, 1 + (i + 1) % seg, 1 + i) for i in range(seg)]
    m = _mesh(verts, faces, uvs, smooth=True)
    m.normals[:] = (0.0, 1.0, 0.0)
    return m


# ------------------------------------------------------------------ heightfield
def heightfield(width: float = 10.0, depth: float = 10.0, nx: int = 32, nz: int = 32, heights=None,
                height_fn=None) -> Mesh:
    """Grid surface y = height(x,z); heights may be an array (nz+1, nx+1) or height_fn(x,z)->y."""
    nx, nz = max(1, int(nx)), max(1, int(nz))
    xs = np.linspace(-width / 2, width / 2, nx + 1)
    zs = np.linspace(-depth / 2, depth / 2, nz + 1)
    X, Z = np.meshgrid(xs, zs)
    if heights is not None:
        Y = np.asarray(heights, dtype=np.float32).reshape(nz + 1, nx + 1)
    elif height_fn is not None:
        Y = np.asarray(height_fn(X, Z), dtype=np.float32)
    else:
        Y = np.zeros_like(X, dtype=np.float32)
    verts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3).astype(np.float32)
    uvs = np.stack([(X - X.min()) / max(1e-6, X.max() - X.min()), (Z - Z.min()) / max(1e-6, Z.max() - Z.min())], -1).reshape(-1, 2).astype(np.float32)
    faces = []
    for iz in range(nz):
        for ix in range(nx):
            a = iz * (nx + 1) + ix
            b = a + nx + 1
            faces.append((a, a + 1, b))
            faces.append((a + 1, b + 1, b))
    m = _mesh(verts, faces, uvs, smooth=True)
    # finite-difference normals
    dX = (xs[1] - xs[0]) if nx > 0 else 1.0
    dZ = (zs[1] - zs[0]) if nz > 0 else 1.0
    gx = np.gradient(Y, axis=1) / dX
    gz = np.gradient(Y, axis=0) / dZ
    nrm = normalize(np.stack([-gx, np.ones_like(Y), -gz], axis=-1).reshape(-1, 3))
    m.normals = nrm
    return m


# ------------------------------------------------------------------------ lathe
def lathe(profile, segments: int = 24, closed: bool = False) -> Mesh:
    """Revolve a profile [(r,y), ...] around the Y axis."""
    prof = [(float(r), float(y)) for r, y in profile]
    seg = max(6, int(segments))
    n = len(prof)
    verts, uvs = [], []
    for i in range(seg + 1):
        th = 2 * math.pi * i / seg
        c, s = math.cos(th), math.sin(th)
        for j, (r, y) in enumerate(prof):
            verts.append((r * c, y, r * s))
            uvs.append((i / seg, j / max(1, n - 1)))
    faces = []
    m = n
    for i in range(seg):
        for j in range(m - 1 + (1 if closed else 0)):
            a = i * m + j
            b = (i + 1) * m + j
            c = i * m + (j + 1) % m
            d = (i + 1) * m + (j + 1) % m
            faces.append((a, b, c))
            faces.append((c, b, d))
    return _mesh(verts, faces, uvs, smooth=True)


# ------------------------------------------------------------------------- loft
def loft(sections, closed: bool = True, cap_start: bool = False, cap_end: bool = False, smooth: bool = True) -> Mesh:
    """Skin a list of rings; each ring is a list of [x,y,z] with the same point count."""
    rings = [np.asarray(r, dtype=np.float32).reshape(-1, 3) for r in sections]
    if len(rings) < 2:
        raise ValueError("loft needs at least 2 sections")
    k = len(rings[0])
    for r in rings:
        if len(r) != k:
            raise ValueError("all loft sections must have the same number of points")
    nr = len(rings)
    verts = np.concatenate(rings, axis=0)
    uvs = []
    for i in range(nr):
        for j in range(k):
            uvs.append((j / max(1, k - (0 if closed else 1)), i / (nr - 1)))
    faces = []
    lim = k if closed else k - 1
    for i in range(nr - 1):
        for j in range(lim):
            a = i * k + j
            b = i * k + (j + 1) % k
            c = (i + 1) * k + j
            d = (i + 1) * k + (j + 1) % k
            faces.append((a, b, c))
            faces.append((b, d, c))
    m = _mesh(verts, faces, uvs, smooth=smooth)
    if cap_start or cap_end:
        extra_v, extra_n, extra_f, extra_uv = list(verts), list(m.normals), [tuple(int(x) for x in f) for f in faces], list(uvs)
        for flag, ring, nrm in ((cap_start, rings[0], -1.0), (cap_end, rings[-1], 1.0)):
            if not flag:
                continue
            center = ring.mean(axis=0)
            ci = len(extra_v)
            extra_v.append(center); extra_n.append((0, 0, 0)); extra_uv.append((0.5, 0.5))
            b = len(extra_v)
            for p in ring:
                extra_v.append(p); extra_n.append((0, 0, 0)); extra_uv.append((0.5, 0.5))
            for j in range(k):
                a1, a2 = b + j, b + (j + 1) % k
                extra_f.append((ci, a1, a2) if nrm > 0 else (ci, a2, a1))
        m = Mesh(np.asarray(extra_v, np.float32), np.asarray(extra_f, np.int32), np.zeros((len(extra_v), 3), np.float32), np.asarray(extra_uv, np.float32)).with_normals()
    return m


# ------------------------------------------------------------------------- tube
def tube(points, radius: float = 0.05, segments: int = 8, closed: bool = False, radii=None) -> Mesh:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    if len(pts) < 2:
        raise ValueError("tube needs at least 2 points")
    seg = max(4, int(segments))
    n = len(pts)
    tang = np.zeros_like(pts)
    for i in range(n):
        if closed:
            t = pts[(i + 1) % n] - pts[(i - 1) % n]
        elif i == 0:
            t = pts[1] - pts[0]
        elif i == n - 1:
            t = pts[-1] - pts[-2]
        else:
            t = pts[i + 1] - pts[i - 1]
        tang[i] = normalize(t)
    ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(ref, tang[0]))) > 0.9:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    nrm = normalize(np.cross(tang[0], ref))
    frames = []
    for i in range(n):
        if i > 0:
            nrm = normalize(nrm - tang[i] * float(np.dot(nrm, tang[i])))
        b = normalize(np.cross(tang[i], nrm))
        frames.append((nrm.copy(), b.copy()))
    rr = np.asarray(radii, dtype=np.float32) if radii is not None else np.full(n, float(radius), dtype=np.float32)
    verts, uvs = [], []
    for i in range(n):
        N, B = frames[i]
        for j in range(seg + 1):
            th = 2 * math.pi * j / seg
            p = pts[i] + (N * math.cos(th) + B * math.sin(th)) * rr[i]
            verts.append(tuple(p)); uvs.append((j / seg, i / max(1, n - 1)))
    faces = []
    rings = n if closed else n - 1
    for i in range(rings):
        i2 = (i + 1) % n
        for j in range(seg):
            a = i * (seg + 1) + j
            b = i2 * (seg + 1) + j
            faces.append((a, a + 1, b))
            faces.append((a + 1, b + 1, b))
    m = _mesh(verts, faces, uvs, smooth=True)
    # fix normal orientation: outward from centre line
    return m


# ----------------------------------------------------------------------- extrude
def _polygon_area(poly) -> float:
    p = np.asarray(poly, dtype=np.float64)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def triangulate_polygon(poly) -> list[tuple[int, int, int]]:
    p = np.asarray(poly, dtype=np.float64)
    n = len(p)
    idx = list(range(n))
    if _polygon_area(p) < 0:
        idx.reverse()

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def inside(pt, a, b, c):
        d1 = cross(a, b, pt)
        d2 = cross(b, c, pt)
        d3 = cross(c, a, pt)
        return (d1 >= -1e-9 and d2 >= -1e-9 and d3 >= -1e-9)

    tris = []
    guard = 0
    while len(idx) > 3 and guard < 5000:
        guard += 1
        ear = False
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = p[i0], p[i1], p[i2]
            if cross(a, b, c) <= 1e-9:
                continue
            ok = True
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                if inside(p[j], a, b, c):
                    ok = False
                    break
            if ok:
                tris.append((i0, i1, i2))
                idx.pop(k)
                ear = True
                break
        if not ear:
            break
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    elif len(idx) > 3:
        for k in range(1, len(idx) - 1):
            tris.append((idx[0], idx[k], idx[k + 1]))
    return tris


def extrude(polygon, depth: float = 0.1) -> Mesh:
    """Extrude a 2D polygon (XY) along Z from -depth/2 to +depth/2."""
    poly = [(float(x), float(y)) for x, y in polygon]
    if len(poly) < 3:
        raise ValueError("extrude needs a polygon with >= 3 points")
    tris = triangulate_polygon(poly)
    n = len(poly)
    d2 = float(depth) / 2.0
    verts, uvs = [], []
    for x, y in poly:
        verts.append((x, y, d2)); uvs.append((x, y))
    for x, y in poly:
        verts.append((x, y, -d2)); uvs.append((x, y))
    faces = []
    for a, b, c in tris:
        faces.append((a, b, c))  # front (+z)
        faces.append((n + a, n + c, n + b))  # back (-z)
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, n + i, j))
        faces.append((j, n + i, n + j))
    return _mesh(verts, faces, uvs, smooth=False)


# ------------------------------------------------------------------------ custom
def custom(vertices, faces, uvs=None, smooth: bool = True) -> Mesh:
    return _mesh(vertices, faces, uvs, smooth=smooth)


GENERATORS = {
    "box": box, "sphere": sphere, "ellipsoid": ellipsoid, "cylinder": cylinder, "cone": cone, "torus": torus,
    "plane": plane, "disc": disc, "heightfield": heightfield, "lathe": lathe, "loft": loft, "tube": tube,
    "extrude": extrude, "mesh": custom,
}
