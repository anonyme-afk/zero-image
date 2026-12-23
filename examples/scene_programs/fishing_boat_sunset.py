# ZERO-IMAGE scene program — "wooden fishing boat on rough seas at sunset"
# Executed by the ZERO-IMAGE visual construction engine (sandboxed Python, math only).
# It builds a persistent scene dict named `scene`; the engine constructs the geometry,
# materials, lighting, water and renders real raster pixels.

# ------------------------------------------------------------------ helpers
def table(t, pts):
    """Piecewise-linear lookup: pts = [(t0, v0), (t1, v1), ...] sorted by t."""
    for i in range(len(pts) - 1):
        t0, v0 = pts[i]
        t1, v1 = pts[i + 1]
        if t <= t1:
            return v0 + (v1 - v0) * (t - t0) / (t1 - t0)
    return pts[-1][1]


# ------------------------------------------------------------------ hull shape tables (t: 0=stern .. 1=bow)
W_T = [(0.0, 0.95), (0.2, 1.12), (0.45, 1.25), (0.65, 1.15), (0.82, 0.85), (0.93, 0.45), (1.0, 0.05)]
D_T = [(0.0, 0.55), (0.3, 0.72), (0.5, 0.78), (0.7, 0.72), (0.88, 0.55), (1.0, 0.22)]
H_T = [(0.0, 0.92), (0.25, 0.78), (0.5, 0.72), (0.75, 0.80), (0.9, 1.02), (1.0, 1.22)]
Z0, Z1 = -3.4, 3.8
LEN = Z1 - Z0
NSEC, NSIDE, NDECK = 18, 7, 5


def hull_ring(z):
    t = (z - Z0) / LEN
    w, d, h = table(t, W_T), table(t, D_T), table(t, H_T)
    pts = []
    for i in range(NSIDE + 1):  # left deck edge -> down -> keel
        th = (math.pi / 2) * i / NSIDE
        pts.append([-w * math.cos(th) ** 0.8, h - (h + d) * math.sin(th) ** 0.9, z])
    for i in range(1, NSIDE + 1):  # keel -> up -> right deck edge
        th = (math.pi / 2) * i / NSIDE
        pts.append([w * math.sin(th) ** 0.8, h - (h + d) * math.cos(th) ** 0.9, z])
    for i in range(1, NDECK):  # across the top back to the left edge
        pts.append([w * (1 - 2 * i / NDECK), h + 0.02, z])
    return pts


hull_sections, deck_sections, rail_l, rail_r, keel_pts = [], [], [], [], []
for i in range(NSEC):
    t = i / (NSEC - 1)
    z = Z0 + t * LEN
    w, d, h = table(t, W_T), table(t, D_T), table(t, H_T)
    hull_sections.append(hull_ring(z))
    deck_sections.append([[-0.92 * w, h + 0.03, z], [-0.45 * w, h + 0.045, z], [0.0, h + 0.05, z],
                          [0.45 * w, h + 0.045, z], [0.92 * w, h + 0.03, z]])
    rail_l.append([-w * 0.985, h + 0.02, z])
    rail_r.append([w * 0.985, h + 0.02, z])
    keel_pts.append([0.0, h - (h + d) + 0.02, z])

objects = [
    {"id": "hull", "type": "loft", "params": {"sections": hull_sections, "closed": True, "cap_start": True, "cap_end": True}, "material": "hull"},
    {"id": "deck", "type": "loft", "params": {"sections": deck_sections, "closed": False}, "material": "deck"},
    {"id": "gunwale_l", "type": "tube", "params": {"points": rail_l, "radius": 0.06, "segments": 8}, "material": "trim"},
    {"id": "gunwale_r", "type": "tube", "params": {"points": rail_r, "radius": 0.06, "segments": 8}, "material": "trim"},
    {"id": "keel", "type": "tube", "params": {"points": keel_pts, "radius": 0.075, "segments": 8}, "material": "trim"},
]

# stem post at the bow
bow_top = [0.0, table(1.0, H_T) + 0.02, Z1 - 0.06]
bow_bottom = [0.0, table(1.0, H_T) - table(1.0, D_T) + 0.03, Z1 - 0.01]
objects.append({"id": "stem_post", "type": "tube", "params": {"points": [bow_top, [0.0, 0.55, Z1 + 0.04], bow_bottom], "radius": 0.065, "segments": 8}, "material": "trim"})

# ---------------------------------------------------------------- railings (stanchions + top rail) on both sides
def rail_side(side):
    posts, tops = [], []
    for i in range(8):
        t = 0.06 + 0.46 * i / 7
        z = Z0 + t * LEN
        w, h = table(t, W_T), table(t, H_T)
        x = side * w * 0.985
        base = [x, h + 0.02, z]
        top = [x, h + 0.62, z]
        posts.append({"id": "post_%s_%d" % ("l" if side < 0 else "r", i), "type": "cylinder",
                      "params": {"radius": 0.028, "height": 0.62, "segments": 8}, "position": [x, h + 0.33, z], "material": "trim"})
        tops.append(top)
    return posts, tops

posts_l, tops_l = rail_side(-1.0)
posts_r, tops_r = rail_side(1.0)
objects += posts_l + posts_r
objects.append({"id": "handrail_l", "type": "tube", "params": {"points": tops_l, "radius": 0.035, "segments": 8}, "material": "trim"})
objects.append({"id": "handrail_r", "type": "tube", "params": {"points": tops_r, "radius": 0.035, "segments": 8}, "material": "trim"})

# ---------------------------------------------------------------- wheelhouse / cabin
objects += [
    {"id": "cabin", "type": "box", "params": {"size": [1.5, 1.08, 1.65]}, "position": [0.0, 1.30, -1.55], "material": "cabin_paint"},
    {"id": "cabin_base", "type": "box", "params": {"size": [1.56, 0.10, 1.72]}, "position": [0.0, 0.80, -1.55], "material": "trim"},
    {"id": "cabin_roof", "type": "box", "params": {"size": [1.78, 0.10, 1.92]}, "position": [0.0, 1.90, -1.55], "material": "trim"},
    {"id": "win_r", "type": "box", "params": {"size": [0.04, 0.44, 0.62]}, "position": [0.752, 1.46, -1.40], "material": "glass"},
    {"id": "win_l", "type": "box", "params": {"size": [0.04, 0.44, 0.62]}, "position": [-0.752, 1.46, -1.40], "material": "glass"},
    {"id": "win_f", "type": "box", "params": {"size": [0.86, 0.42, 0.04]}, "position": [0.0, 1.46, -0.750], "material": "glass"},
    {"id": "win_f2", "type": "box", "params": {"size": [0.40, 0.34, 0.04]}, "position": [0.0, 1.50, -2.332], "material": "glass"},
    {"id": "door", "type": "box", "params": {"size": [0.52, 0.86, 0.03]}, "position": [-0.30, 1.20, -0.755], "material": "trim"},
    {"id": "roof_rack", "type": "box", "params": {"size": [1.2, 0.08, 0.10]}, "position": [0.0, 2.02, -1.55], "material": "metal"},
    {"id": "exhaust", "type": "cylinder", "params": {"radius": 0.07, "height": 0.55, "segments": 10}, "position": [0.45, 2.20, -2.05], "material": "metal"},
    {"id": "antenna", "type": "cylinder", "params": {"radius": 0.018, "height": 1.5, "segments": 6}, "position": [-0.55, 2.72, -1.9], "material": "metal"},
    {"id": "lamp_cabin", "type": "sphere", "params": {"radius": 0.09, "segments": 12, "rings": 8}, "position": [0.0, 1.99, -0.62], "material": "lamp"},
]

# ---------------------------------------------------------------- mast, boom, rigging
MAST_Z = 0.35
objects += [
    {"id": "mast", "type": "cylinder", "params": {"radius": 0.095, "radius_top": 0.06, "height": 4.5, "segments": 14}, "position": [0.0, 3.0, MAST_Z], "material": "trim"},
    {"id": "mast_band", "type": "cylinder", "params": {"radius": 0.11, "height": 0.10, "segments": 14}, "position": [0.0, 3.4, MAST_Z], "material": "metal"},
    {"id": "boom", "type": "cylinder", "params": {"radius": 0.055, "height": 2.5, "segments": 10}, "position": [0.0, 2.05, -0.85], "rotation": [90, 0, 0], "material": "trim"},
    {"id": "mast_lamp", "type": "sphere", "params": {"radius": 0.11, "segments": 12, "rings": 8}, "position": [0.0, 5.30, MAST_Z], "material": "lamp"},
]
top = [0.0, 5.22, MAST_Z]
objects += [
    {"id": "stay_bow", "type": "tube", "params": {"points": [top, [0.0, 1.26, Z1 - 0.02]], "radius": 0.016, "segments": 5}, "material": "rope"},
    {"id": "stay_stern", "type": "tube", "params": {"points": [top, [0.0, 0.95, Z0 + 0.05]], "radius": 0.016, "segments": 5}, "material": "rope"},
    {"id": "shroud_l", "type": "tube", "params": {"points": [[0.0, 4.2, MAST_Z], [-1.02, 0.80, MAST_Z - 0.15]], "radius": 0.014, "segments": 5}, "material": "rope"},
    {"id": "shroud_r", "type": "tube", "params": {"points": [[0.0, 4.2, MAST_Z], [1.02, 0.80, MAST_Z - 0.15]], "radius": 0.014, "segments": 5}, "material": "rope"},
]

# ---------------------------------------------------------------- deck cargo & fishing gear
objects += [
    {"id": "crate1", "type": "box", "params": {"size": [0.58, 0.46, 0.62]}, "position": [-0.42, 1.02, 0.95], "rotation": [0, 14, 0], "material": "crate"},
    {"id": "crate2", "type": "box", "params": {"size": [0.46, 0.38, 0.52]}, "position": [0.44, 0.99, 1.30], "rotation": [0, -20, 0], "material": "crate"},
    {"id": "crate3", "type": "box", "params": {"size": [0.42, 0.34, 0.44]}, "position": [-0.36, 0.95, 1.85], "rotation": [0, 32, 0], "material": "crate"},
    {"id": "barrel", "type": "lathe", "params": {"profile": [[0.20, 0.0], [0.27, 0.12], [0.30, 0.35], [0.27, 0.58], [0.20, 0.70]], "segments": 18}, "position": [0.58, 0.78, 0.30], "material": "barrel"},
    {"id": "barrel2", "type": "lathe", "params": {"profile": [[0.17, 0.0], [0.23, 0.10], [0.26, 0.30], [0.23, 0.50], [0.17, 0.60]], "segments": 18}, "position": [-0.68, 0.80, -0.20], "material": "barrel"},
    {"id": "winch_drum", "type": "cylinder", "params": {"radius": 0.16, "height": 0.42, "segments": 16}, "position": [0.0, 0.95, -0.25], "rotation": [0, 0, 90], "material": "metal"},
    {"id": "net_pile", "type": "sphere", "params": {"radius": 1.0, "radii": [0.55, 0.20, 0.42], "segments": 20, "rings": 10}, "position": [-0.30, 0.92, 0.35], "material": "net"},
]
# life ring on the wheelhouse side
objects.append({"id": "life_ring", "type": "torus", "params": {"major_radius": 0.26, "minor_radius": 0.075, "segments": 24, "rings": 10},
                "position": [0.80, 1.22, -1.95], "rotation": [0, 0, 90], "material": "buoy"})
# fenders hanging on the camera side
for k, zz in enumerate([-0.7, 0.6, 1.7]):
    ww = table((zz - Z0) / LEN, W_T)
    objects.append({"id": "fender_%d" % k, "type": "sphere", "params": {"radius": 1.0, "radii": [0.13, 0.24, 0.13], "segments": 14, "rings": 8},
                    "position": [ww * 1.04, 0.42, zz], "material": "buoy"})

# fishing rods over the stern with lines into the water
for k, (ang, length) in enumerate([(-0.35, 2.6), (0.0, 3.0), (0.4, 2.4)]):
    bx = -0.55 + 0.55 * k
    base = [bx, 1.05, Z0 + 0.25]
    dx, dy, dz = math.sin(ang) * 0.55, 0.45, -0.95
    tip = [base[0] + dx * length * 0.45, base[1] + dy * length * 0.75, base[2] + dz * length * 0.45]
    objects.append({"id": "rod_%d" % k, "type": "tube", "params": {"points": [base, tip], "radius": 0.018, "segments": 6}, "material": "metal"})
    objects.append({"id": "line_%d" % k, "type": "tube", "params": {"points": [tip, [tip[0], -0.05, tip[2] - 0.2]], "radius": 0.006, "segments": 4}, "material": "rope"})

# ---------------------------------------------------------------- ocean, sky, camera, lights
scene = {
    "name": "wooden fishing boat on rough seas at sunset",
    "camera": {"position": [6.0, 2.8, -7.8], "target": [0.0, 1.85, 0.3], "fov": 44},
    "environment": {
        "sky": {"zenith": [0.14, 0.20, 0.50], "horizon": [1.0, 0.42, 0.16], "ground": [0.08, 0.07, 0.10],
                "sun_color": [1.0, 0.60, 0.28], "sun_size": 0.035, "sun_glow": 0.7,
                "cloud_cover": 0.50, "cloud_color": [1.0, 0.62, 0.42], "cloud_dark": [0.20, 0.13, 0.28],
                "cloud_scale": 1.0, "cloud_seed": 2.0},
        "ambient": 0.55, "fog_density": 0.0075, "fog_color": [0.95, 0.52, 0.32], "exposure": 1.02},
    "lights": [
        {"type": "directional", "direction": [0.8864, -0.0436, -0.4609], "color": [1.0, 0.58, 0.30], "intensity": 3.6, "shadows": True},
        {"type": "directional", "direction": [-0.56, -0.42, 0.71], "color": [0.72, 0.84, 1.0], "intensity": 0.9, "shadows": False},
        {"type": "point", "position": [0.0, 1.45, -1.40], "color": [1.0, 0.72, 0.42], "intensity": 5.0, "shadows": False},
    ],
    "materials": {
        "hull": {"albedo": [0.20, 0.36, 0.55], "roughness": 0.45, "texture": "wood", "texture_scale": 1.2},
        "deck": {"albedo": [0.50, 0.35, 0.20], "roughness": 0.78, "texture": "planks", "texture_scale": 1.0},
        "trim": {"albedo": [0.30, 0.18, 0.09], "roughness": 0.62, "texture": "wood", "texture_scale": 2.0},
        "cabin_paint": {"albedo": [0.92, 0.88, 0.78], "roughness": 0.42, "texture": "wood", "texture_scale": 0.7},
        "glass": {"albedo": [0.05, 0.08, 0.10], "roughness": 0.08, "opacity": 0.85, "emission": [1.0, 0.65, 0.30], "emission_strength": 0.55},
        "metal": {"albedo": [0.55, 0.56, 0.60], "roughness": 0.28, "metallic": 0.9, "texture": "metal"},
        "crate": {"albedo": [0.58, 0.42, 0.24], "roughness": 0.8, "texture": "planks", "texture_scale": 2.2},
        "barrel": {"albedo": [0.42, 0.24, 0.12], "roughness": 0.7, "texture": "wood", "texture_scale": 2.0},
        "rope": {"albedo": [0.55, 0.47, 0.33], "roughness": 0.9, "texture": "rope", "texture_scale": 4.0},
        "net": {"albedo": [0.16, 0.30, 0.24], "roughness": 0.9, "texture": "fabric", "texture_scale": 3.0},
        "buoy": {"albedo": [0.95, 0.32, 0.06], "roughness": 0.55, "texture": "fabric", "texture_scale": 2.0},
        "lamp": {"albedo": [1.0, 0.85, 0.55], "emission": [1.0, 0.72, 0.35], "emission_strength": 7.0, "roughness": 0.4},
    },
    "objects": objects,
    "water": {"enabled": True, "level": 0.0, "center": [0.0, 10.0], "size": [180.0, 180.0], "resolution": [120, 120],
              "wave_height": 0.27, "wave_length": 5.2, "wave_speed": 0.6, "choppiness": 0.5,
              "deep_color": [0.004, 0.022, 0.048], "shallow_color": [0.016, 0.085, 0.125],
              "foam": 0.62, "foam_color": [0.97, 0.98, 1.0], "reflection": 0.58, "roughness": 0.045, "seed": 1.0},
    "post": {"bloom": 0.34, "bloom_threshold": 0.75, "vignette": 0.26, "grain": 0.012, "saturation": 1.12, "contrast": 1.08, "sharpen": 0.3},
    "render": {"width": 768, "height": 432},
}
