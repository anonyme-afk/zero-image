# ZERO-IMAGE scene program — "a red apple" (final generation test #1)
# Pure Python + math (sandboxed). Builds a parametric apple surface (custom mesh), curved stem,
# veined leaf, wooden table and a studio lighting rig, then the engine renders real raster pixels.

def table(t, pts):
    for i in range(len(pts) - 1):
        t0, v0 = pts[i]
        t1, v1 = pts[i + 1]
        if t <= t1:
            return v0 + (v1 - v0) * (t - t0) / (t1 - t0)
    return pts[-1][1]

# ------------------------------------------------------------------ apple body (parametric surface)
# v: 0 = bottom dimple centre ... 1 = top dimple centre
R_T = [(0.0, 0.10), (0.03, 0.26), (0.08, 0.46), (0.16, 0.66), (0.27, 0.82), (0.40, 0.92),
       (0.52, 0.955), (0.62, 0.95), (0.72, 0.89), (0.81, 0.79), (0.89, 0.64), (0.94, 0.47),
       (0.975, 0.30), (0.995, 0.10), (1.0, 0.03)]
Y_T = [(0.0, -0.655), (0.03, -0.70), (0.10, -0.72), (0.20, -0.665), (0.35, -0.50), (0.50, -0.26),
       (0.62, -0.02), (0.72, 0.20), (0.82, 0.40), (0.90, 0.54), (0.955, 0.60), (0.985, 0.575),
       (1.0, 0.50)]
NR, NS = 30, 56
verts, uvs, faces = [], [], []
for i in range(NR + 1):
    v = i / NR
    r = table(v, R_T)
    y = table(v, Y_T)
    lobe = 1.0 + 0.05 * math.cos(5.0 * 2.0 * math.pi * 0)  # placeholder (overwritten per angle)
    for j in range(NS + 1):
        th = 2.0 * math.pi * j / NS
        rr = r * (1.0 + 0.05 * math.cos(5.0 * th) * (math.sin(math.pi * v) ** 0.7))
        verts.append([rr * math.cos(th), y, rr * math.sin(th)])
        uvs.append([j / NS, v])
for i in range(NR):
    for j in range(NS):
        a = i * (NS + 1) + j
        b = a + NS + 1
        faces.append([a, b, a + 1])
        faces.append([a + 1, b, b + 1])
apple_mesh = {"vertices": verts, "faces": faces, "uvs": uvs, "smooth": True}

# ------------------------------------------------------------------ stem (curved tube with taper)
stem_pts = [[0.0, 0.50, 0.0], [0.01, 0.66, 0.005], [0.045, 0.82, 0.015], [0.095, 0.96, 0.02]]
stem_radii = [0.060, 0.052, 0.042, 0.030]

# ------------------------------------------------------------------ leaf (custom mesh + midrib)
LEAF_LEN = 0.86
LEAF_POS = [0.075, 0.885, 0.02]
LEAF_ROT = [0, 0, 26.0]
lv, luv, lf = [], [], []
NL = 14
for i in range(NL + 1):
    t = i / NL
    w = 0.25 * (math.sin(math.pi * t) ** 0.72) if 0.0 < t < 1.0 else 0.0
    for k, u in enumerate([-1.0, 0.0, 1.0]):
        lv.append([t * LEAF_LEN, u * w, 0.055 * math.sin(math.pi * t) * (1.0 - abs(u))])
        luv.append([t, 0.5 + 0.5 * u])
for i in range(NL):
    for k in range(2):
        a = i * 3 + k
        b = a + 3
        lf.append([a, b, a + 1])
        lf.append([a + 1, b, b + 1])
leaf_mesh = {"vertices": lv, "faces": lf, "uvs": luv, "smooth": True}

objects = [
    {"id": "apple", "type": "mesh", "params": apple_mesh, "material": "apple"},
    {"id": "stem", "type": "tube", "params": {"points": stem_pts, "radii": stem_radii, "segments": 10}, "material": "stem"},
    {"id": "leaf", "type": "mesh", "params": leaf_mesh, "position": LEAF_POS, "rotation": LEAF_ROT, "material": "leaf"},
    {"id": "leaf_rib", "type": "tube", "params": {"points": [[0.03, 0.0, 0.045], [0.45, 0.0, 0.065], [0.84, 0.0, 0.035]], "radius": 0.013, "segments": 6},
     "position": LEAF_POS, "rotation": LEAF_ROT, "material": "leaf_rib"},
    {"id": "table", "type": "plane", "params": {"width": 26, "depth": 26}, "position": [0.0, -0.72, 0.0], "material": "table"},
]

scene = {
    "name": "a red apple on a wooden table",
    "camera": {"position": [0.0, 0.46, -3.95], "target": [0.0, 0.17, 0.0], "fov": 40},
    "environment": {
        "sky": {"zenith": [0.045, 0.06, 0.09], "horizon": [0.30, 0.215, 0.155], "ground": [0.05, 0.04, 0.035],
                "sun_color": [1.0, 0.85, 0.7], "sun_size": 0.02, "sun_glow": 0.0,
                "cloud_cover": 0.0, "cloud_color": [1, 1, 1], "cloud_dark": [0.5, 0.5, 0.5],
                "cloud_scale": 1.0, "cloud_seed": 1.0},
        "ambient": 0.40, "fog_density": 0.016, "fog_color": [0.30, 0.215, 0.155], "exposure": 1.0},
    "lights": [
        {"type": "directional", "direction": [0.45, -0.75, 0.55], "color": [1.0, 0.96, 0.90], "intensity": 2.35, "shadows": True},
        {"type": "directional", "direction": [-0.60, -0.25, 0.60], "color": [0.65, 0.78, 1.0], "intensity": 0.95, "shadows": False},
        {"type": "point", "position": [0.75, 0.72, 1.35], "color": [1.0, 0.70, 0.40], "intensity": 7.5, "shadows": False},
        {"type": "point", "position": [-1.45, 0.45, -2.1], "color": [1.0, 0.93, 0.86], "intensity": 2.0, "shadows": False},
    ],
    "materials": {
        "apple": {"albedo": [0.62, 0.09, 0.06], "roughness": 0.24, "metallic": 0.0, "texture": "mottle", "texture_scale": 1.5, "bump": 0.06},
        "stem": {"albedo": [0.30, 0.18, 0.08], "roughness": 0.85, "texture": "wood", "texture_scale": 3.0},
        "leaf": {"albedo": [0.12, 0.36, 0.10], "roughness": 0.5, "texture": "mottle", "texture_scale": 2.2, "bump": 0.12},
        "leaf_rib": {"albedo": [0.22, 0.44, 0.14], "roughness": 0.6},
        "table": {"albedo": [0.24, 0.14, 0.08], "roughness": 0.55, "texture": "planks", "texture_scale": 1.1},
    },
    "objects": objects,
    "post": {"bloom": 0.18, "bloom_threshold": 0.82, "vignette": 0.22, "grain": 0.010, "saturation": 1.06, "contrast": 1.06, "sharpen": 0.25},
    "render": {"width": 768, "height": 768},
}
