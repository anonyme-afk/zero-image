# ZERO-IMAGE scene program — "medieval castle on a hill at dusk" (generalisation example)
# Demonstrates that the engine is subject-agnostic: heightfield terrain, stone keep and curtain
# walls, cylindrical towers with conical roofs, battlements, gate, windows, flag, trees, rocks,
# a reflective lake and a cloudy dusk sky. Pure Python + math, executed in the ZERO-IMAGE sandbox.

def hill_height(x, z):
    r2 = x * x + z * z
    base = 6.2 * math.exp(-r2 / 170.0)
    ridge = 0.9 * math.exp(-((x - 10.0) ** 2 + (z + 12.0) ** 2) / 60.0)
    bumps = 0.35 * math.sin(x * 0.55) * math.cos(z * 0.45) + 0.18 * math.sin(x * 1.3 + z * 0.9)
    return base + ridge + bumps * (0.3 + 0.7 * math.exp(-r2 / 400.0))

# ------------------------------------------------------------------ terrain heightfield
NX, NZ, TW, TD = 56, 56, 70.0, 70.0
heights = []
for iz in range(NZ + 1):
    z = -TD / 2 + TD * iz / NZ
    row = []
    for ix in range(NX + 1):
        x = -TW / 2 + TW * ix / NX
        row.append(hill_height(x, z))
    heights.append(row)

TOP = hill_height(0.0, 0.0)          # ≈ 6.2
PLATEAU = TOP - 0.15

objects = [
    {"id": "terrain", "type": "heightfield", "params": {"width": TW, "depth": TD, "nx": NX, "nz": NZ, "heights": heights}, "material": "grass"},
]

# ------------------------------------------------------------------ castle (keep, walls, towers)
objects += [
    {"id": "keep", "type": "box", "params": {"size": [7.0, 7.5, 7.0]}, "position": [0.0, PLATEAU + 3.75, 0.0], "material": "stone"},
    {"id": "keep_roof", "type": "box", "params": {"size": [7.6, 0.35, 7.6]}, "position": [0.0, PLATEAU + 7.6, 0.0], "material": "roof"},
]
# curtain walls
WALL_H = 3.4
for wid, size, pos in [
    ("wall_n", [15.0, WALL_H, 0.8], [0.0, PLATEAU + WALL_H / 2, 7.6]),
    ("wall_s", [15.0, WALL_H, 0.8], [0.0, PLATEAU + WALL_H / 2, -7.6]),
    ("wall_e", [0.8, WALL_H, 15.0], [7.6, PLATEAU + WALL_H / 2, 0.0]),
    ("wall_w", [0.8, WALL_H, 15.0], [-7.6, PLATEAU + WALL_H / 2, 0.0]),
]:
    objects.append({"id": wid, "type": "box", "params": {"size": size}, "position": pos, "material": "stone"})

# battlements on the walls
for side, n in (("n", 12), ("s", 12), ("e", 12), ("w", 12)):
    for i in range(n):
        t = -7.0 + 14.0 * i / (n - 1)
        if side == "n":   p = [t, PLATEAU + WALL_H + 0.35, 7.6]
        elif side == "s": p = [t, PLATEAU + WALL_H + 0.35, -7.6]
        elif side == "e": p = [7.6, PLATEAU + WALL_H + 0.35, t]
        else:             p = [-7.6, PLATEAU + WALL_H + 0.35, t]
        objects.append({"id": "merlon_%s_%d" % (side, i), "type": "box", "params": {"size": [0.75, 0.7, 0.75]},
                        "position": p, "material": "stone"})

# corner towers with conical roofs
for k, (sx, sz) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
    tx, tz = 7.6 * sx, 7.6 * sz
    objects += [
        {"id": "tower_%d" % k, "type": "cylinder", "params": {"radius": 1.75, "radius_top": 1.6, "height": 9.0, "segments": 20},
         "position": [tx, PLATEAU + 4.5, tz], "material": "stone"},
        {"id": "tower_roof_%d" % k, "type": "cone", "params": {"radius": 2.1, "height": 3.6, "segments": 20},
         "position": [tx, PLATEAU + 9.0 + 1.8, tz], "material": "roof"},
        {"id": "tower_band_%d" % k, "type": "torus", "params": {"major_radius": 1.7, "minor_radius": 0.16, "segments": 20, "rings": 8},
         "position": [tx, PLATEAU + 8.9, tz], "material": "stone_dark"},
    ]

# gate (south wall, facing the camera side) + portcullis
objects += [
    {"id": "gate_arch", "type": "box", "params": {"size": [2.6, 2.8, 1.0]}, "position": [0.0, PLATEAU + 1.4, -7.7], "material": "stone_dark"},
    {"id": "gate_door", "type": "box", "params": {"size": [2.0, 2.3, 0.25]}, "position": [0.0, PLATEAU + 1.15, -8.2], "material": "wood_dark"},
    {"id": "gate_light", "type": "sphere", "params": {"radius": 0.22, "segments": 12, "rings": 8}, "position": [0.0, PLATEAU + 3.35, -8.05], "material": "lamp"},
]
# keep windows (emissive) on the camera-facing sides
for row, wy in enumerate([PLATEAU + 2.6, PLATEAU + 5.0]):
    for col, wx in enumerate([-2.0, 0.0, 2.0]):
        objects.append({"id": "kwin_s_%d_%d" % (row, col), "type": "box", "params": {"size": [0.55, 1.0, 0.12]},
                        "position": [wx, wy, -3.53], "material": "window"})
    for col, wz in enumerate([-2.0, 0.0, 2.0]):
        objects.append({"id": "kwin_w_%d_%d" % (row, col), "type": "box", "params": {"size": [0.12, 1.0, 0.55]},
                        "position": [-3.53, wy, wz], "material": "window"})

# flag pole + banner on the keep roof
objects += [
    {"id": "flag_pole", "type": "cylinder", "params": {"radius": 0.07, "height": 3.4, "segments": 8}, "position": [0.0, PLATEAU + 9.4, 0.0], "material": "wood_dark"},
    {"id": "banner", "type": "box", "params": {"size": [1.7, 1.05, 0.05]}, "position": [0.95, PLATEAU + 10.35, 0.0], "material": "banner"},
]

# ------------------------------------------------------------------ trees and rocks on the slopes
def ground(x, z):
    return hill_height(x, z)

for k in range(16):
    ang = 0.45 + k * 0.39
    rad = 11.5 + 2.8 * math.sin(k * 1.7)
    x, z = rad * math.cos(ang), rad * math.sin(ang)
    y = ground(x, z)
    h = 1.6 + 0.5 * math.sin(k * 2.3)
    objects.append({"id": "tree_trunk_%d" % k, "type": "cylinder", "params": {"radius": 0.22, "height": h, "segments": 8},
                    "position": [x, y + h / 2, z], "material": "wood_dark"})
    objects.append({"id": "tree_crown_%d" % k, "type": "cone", "params": {"radius": 1.25 + 0.25 * math.sin(k), "height": 3.2 + 0.5 * math.cos(k * 1.1), "segments": 12},
                    "position": [x, y + h + 1.4, z], "material": "foliage"})

for k in range(10):
    ang = 1.1 + k * 0.63
    rad = 9.0 + 3.5 * math.cos(k * 1.3)
    x, z = rad * math.cos(ang), rad * math.sin(ang)
    objects.append({"id": "rock_%d" % k, "type": "sphere", "params": {"radius": 1.0, "radii": [0.9 + 0.3 * math.sin(k), 0.55 + 0.2 * math.cos(k * 2.0), 0.8 + 0.25 * math.sin(k * 1.6)], "segments": 12, "rings": 8},
                    "position": [x, ground(x, z) + 0.25, z], "rotation": [0, k * 37.0, 0], "material": "rock"})

# ------------------------------------------------------------------ world
scene = {
    "name": "medieval castle on a hill at dusk",
    "camera": {"position": [22.0, 15.0, -30.0], "target": [0.0, 7.6, 0.0], "fov": 46},
    "environment": {
        "sky": {"zenith": [0.16, 0.22, 0.44], "horizon": [0.82, 0.54, 0.40], "ground": [0.07, 0.07, 0.08],
                "sun_color": [1.0, 0.66, 0.38], "sun_size": 0.03, "sun_glow": 0.6,
                "cloud_cover": 0.66, "cloud_color": [0.86, 0.66, 0.56], "cloud_dark": [0.20, 0.19, 0.28],
                "cloud_scale": 1.1, "cloud_seed": 4.0},
        "ambient": 0.46, "fog_density": 0.008, "fog_color": [0.62, 0.50, 0.46], "exposure": 1.05},
    "lights": [
        {"type": "directional", "direction": [0.72, -0.30, 0.62], "color": [1.0, 0.74, 0.52], "intensity": 2.9, "shadows": True},
        {"type": "directional", "direction": [-0.5, -0.55, -0.65], "color": [0.55, 0.68, 1.0], "intensity": 1.15, "shadows": False},
    ],
    "materials": {
        "grass": {"albedo": [0.20, 0.36, 0.15], "roughness": 0.92, "texture": "terrain", "texture_scale": 0.35},
        "stone": {"albedo": [0.64, 0.62, 0.58], "roughness": 0.85, "texture": "stone", "texture_scale": 0.8, "bump": 0.5},
        "stone_dark": {"albedo": [0.34, 0.33, 0.32], "roughness": 0.88, "texture": "stone", "texture_scale": 1.0, "bump": 0.4},
        "roof": {"albedo": [0.46, 0.11, 0.09], "roughness": 0.62, "texture": "brick", "texture_scale": 1.6},
        "wood_dark": {"albedo": [0.26, 0.17, 0.10], "roughness": 0.8, "texture": "wood", "texture_scale": 2.0},
        "window": {"albedo": [1.0, 0.75, 0.35], "emission": [1.0, 0.66, 0.28], "emission_strength": 4.5, "roughness": 0.3},
        "lamp": {"albedo": [1.0, 0.85, 0.55], "emission": [1.0, 0.72, 0.35], "emission_strength": 8.0, "roughness": 0.4},
        "banner": {"albedo": [0.72, 0.10, 0.10], "roughness": 0.75, "texture": "fabric", "texture_scale": 1.5},
        "foliage": {"albedo": [0.09, 0.28, 0.10], "roughness": 0.9, "texture": "terrain", "texture_scale": 1.2},
        "rock": {"albedo": [0.40, 0.39, 0.37], "roughness": 0.9, "texture": "stone", "texture_scale": 1.3},
    },
    "objects": objects,
    "water": {"enabled": True, "level": 0.9, "center": [0.0, 0.0], "size": [110.0, 110.0], "resolution": [96, 96],
              "wave_height": 0.10, "wave_length": 6.0, "wave_speed": 0.3, "choppiness": 0.3,
              "deep_color": [0.015, 0.05, 0.10], "shallow_color": [0.04, 0.13, 0.16],
              "foam": 0.15, "foam_color": [0.9, 0.93, 0.95], "reflection": 0.85, "roughness": 0.03, "seed": 3.0},
    "post": {"bloom": 0.30, "bloom_threshold": 0.78, "vignette": 0.25, "grain": 0.012, "saturation": 1.06, "contrast": 1.08, "sharpen": 0.28},
    "render": {"width": 768, "height": 432},
}
