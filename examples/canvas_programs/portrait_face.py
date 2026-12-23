# ZERO-IMAGE canvas program — "portrait of a face" (LLM instructions, 2D paint layers).
# No photo goes in: the LLM describes the face as layered 2D paint operations; the engine
# rasterises this to a target image and the gradient-descent blob painter learns it from noise.

W, H = 176, 220
SKIN = [0.86, 0.67, 0.55]
SKIN_LIGHT = [0.98, 0.85, 0.74]
SKIN_SHADOW = [0.60, 0.42, 0.34]
HAIR = [0.15, 0.10, 0.075]
HAIR_HI = [0.34, 0.23, 0.16]

layers = []

# ------------------------------------------------------------------ background (soft studio)
# (background is defined in the dict below)

# ------------------------------------------------------------------ shoulders / clothing
layers += [
    {"type": "ellipse", "center": [0.5, 1.06], "radii": [0.46, 0.22], "color": [0.17, 0.20, 0.28], "feather": 0.12},
    {"type": "ellipse", "center": [0.5, 0.98], "radii": [0.16, 0.07], "color": [0.12, 0.14, 0.20], "opacity": 0.8, "feather": 0.5},
]

# ------------------------------------------------------------------ neck
layers += [
    {"type": "ellipse", "center": [0.5, 0.775], "radii": [0.095, 0.14], "color": [0.80, 0.61, 0.50], "feather": 0.06},
    {"type": "ellipse", "center": [0.5, 0.725], "radii": [0.090, 0.045], "color": [0.46, 0.31, 0.25], "opacity": 0.65, "feather": 0.8, "blend": "multiply"},
]

# ------------------------------------------------------------------ hair (back mass)
layers += [
    {"type": "ellipse", "center": [0.5, 0.33], "radii": [0.250, 0.185], "color": HAIR, "feather": 0.10},
    {"type": "ellipse", "center": [0.295, 0.47], "radii": [0.085, 0.165], "rotation": -6, "color": HAIR, "feather": 0.14},
    {"type": "ellipse", "center": [0.705, 0.47], "radii": [0.085, 0.165], "rotation": 6, "color": HAIR, "feather": 0.14},
]

# ------------------------------------------------------------------ ears
for sx in (-1, 1):
    layers.append({"type": "ellipse", "center": [0.5 + sx * 0.212, 0.47], "radii": [0.026, 0.055],
                   "color": [0.79, 0.59, 0.48], "feather": 0.12})

# ------------------------------------------------------------------ face (cranium + jaw)
layers += [
    {"type": "ellipse", "center": [0.5, 0.405], "radii": [0.212, 0.235], "color": SKIN, "feather": 0.04},
    {"type": "ellipse", "center": [0.5, 0.555], "radii": [0.158, 0.175], "color": SKIN, "feather": 0.06},
]

# ------------------------------------------------------------------ face shading / modelling
layers += [
    # side shadows (temples + jaw)
    {"type": "ellipse", "center": [0.305, 0.46], "radii": [0.045, 0.165], "color": SKIN_SHADOW, "opacity": 0.55, "feather": 0.9, "blend": "multiply"},
    {"type": "ellipse", "center": [0.695, 0.46], "radii": [0.045, 0.165], "color": SKIN_SHADOW, "opacity": 0.55, "feather": 0.9, "blend": "multiply"},
    # forehead light
    {"type": "ellipse", "center": [0.485, 0.295], "radii": [0.130, 0.065], "color": SKIN_LIGHT, "opacity": 0.55, "feather": 0.9, "blend": "screen"},
    # cheeks light + blush
    {"type": "ellipse", "center": [0.405, 0.515], "radii": [0.070, 0.060], "color": SKIN_LIGHT, "opacity": 0.40, "feather": 0.9, "blend": "screen"},
    {"type": "ellipse", "center": [0.595, 0.515], "radii": [0.070, 0.060], "color": SKIN_LIGHT, "opacity": 0.40, "feather": 0.9, "blend": "screen"},
    {"type": "ellipse", "center": [0.385, 0.545], "radii": [0.055, 0.040], "color": [0.88, 0.48, 0.44], "opacity": 0.35, "feather": 0.95, "blend": "screen"},
    {"type": "ellipse", "center": [0.615, 0.545], "radii": [0.055, 0.040], "color": [0.88, 0.48, 0.44], "opacity": 0.35, "feather": 0.95, "blend": "screen"},
    # under-cheekbone / jaw shadow
    {"type": "ellipse", "center": [0.36, 0.60], "radii": [0.045, 0.050], "color": SKIN_SHADOW, "opacity": 0.40, "feather": 0.9, "blend": "multiply"},
    {"type": "ellipse", "center": [0.64, 0.60], "radii": [0.045, 0.050], "color": SKIN_SHADOW, "opacity": 0.40, "feather": 0.9, "blend": "multiply"},
    # chin light and shadow
    {"type": "ellipse", "center": [0.5, 0.665], "radii": [0.050, 0.028], "color": SKIN_LIGHT, "opacity": 0.35, "feather": 0.9, "blend": "screen"},
    {"type": "ellipse", "center": [0.5, 0.705], "radii": [0.070, 0.022], "color": SKIN_SHADOW, "opacity": 0.45, "feather": 0.9, "blend": "multiply"},
]

# ------------------------------------------------------------------ nose
layers += [
    {"type": "ellipse", "center": [0.5, 0.475], "radii": [0.020, 0.085], "color": SKIN_LIGHT, "opacity": 0.50, "feather": 0.85, "blend": "screen"},
    {"type": "ellipse", "center": [0.468, 0.495], "radii": [0.014, 0.078], "color": SKIN_SHADOW, "opacity": 0.50, "feather": 0.9, "blend": "multiply"},
    {"type": "ellipse", "center": [0.532, 0.495], "radii": [0.014, 0.078], "color": SKIN_SHADOW, "opacity": 0.50, "feather": 0.9, "blend": "multiply"},
    {"type": "ellipse", "center": [0.5, 0.548], "radii": [0.050, 0.022], "color": [0.46, 0.30, 0.24], "opacity": 0.55, "feather": 0.85, "blend": "multiply"},
    {"type": "ellipse", "center": [0.474, 0.553], "radii": [0.013, 0.008], "color": [0.25, 0.15, 0.12], "opacity": 0.75, "feather": 0.5},
    {"type": "ellipse", "center": [0.526, 0.553], "radii": [0.013, 0.008], "color": [0.25, 0.15, 0.12], "opacity": 0.75, "feather": 0.5},
    {"type": "ellipse", "center": [0.5, 0.530], "radii": [0.020, 0.017], "color": [1.0, 0.90, 0.82], "opacity": 0.40, "feather": 0.8, "blend": "add"},
    # philtrum
    {"type": "ellipse", "center": [0.5, 0.566], "radii": [0.012, 0.012], "color": SKIN_SHADOW, "opacity": 0.28, "feather": 0.9, "blend": "multiply"},
]

# ------------------------------------------------------------------ eyes + eyebrows
for sx in (-1, 1):
    ex = 0.5 + sx * 0.092          # eye centre x
    layers += [
        # eye socket shadow
        {"type": "ellipse", "center": [ex, 0.428], "radii": [0.062, 0.032], "color": SKIN_SHADOW, "opacity": 0.45, "feather": 0.9, "blend": "multiply"},
        # sclera
        {"type": "ellipse", "center": [ex, 0.430], "radii": [0.043, 0.021], "color": [0.93, 0.92, 0.90], "feather": 0.12},
        # iris / pupil / catchlight (gaze slightly toward viewer)
        {"type": "ellipse", "center": [ex + 0.002, 0.430], "radii": [0.0185, 0.0185], "color": [0.30, 0.20, 0.12], "feather": 0.10},
        {"type": "ellipse", "center": [ex + 0.002, 0.430], "radii": [0.0095, 0.0095], "color": [0.02, 0.02, 0.03], "feather": 0.10},
        {"type": "ellipse", "center": [ex - 0.005, 0.424], "radii": [0.0040, 0.0040], "color": [1.0, 1.0, 1.0], "opacity": 0.95, "feather": 0.4, "blend": "add"},
        # upper lid line
        {"type": "line", "points": [[ex - 0.048, 0.434], [ex - 0.022, 0.414], [ex + 0.002, 0.409], [ex + 0.026, 0.414], [ex + 0.048, 0.432]],
         "width": 0.011, "color": [0.14, 0.09, 0.07], "feather": 0.009},
        # lower lid subtle
        {"type": "line", "points": [[ex - 0.040, 0.441], [ex, 0.452], [ex + 0.040, 0.440]],
         "width": 0.006, "color": [0.50, 0.34, 0.28], "opacity": 0.55, "feather": 0.011},
        # eyebrow
        {"type": "line", "points": [[ex - sx * 0.055, 0.386], [ex - sx * 0.010, 0.372], [ex + sx * 0.052, 0.382]],
         "width": 0.018, "color": [0.20, 0.13, 0.09], "feather": 0.012},
    ]

# ------------------------------------------------------------------ mouth
layers += [
    {"type": "ellipse", "center": [0.5, 0.588], "radii": [0.062, 0.014], "color": [0.70, 0.30, 0.30], "feather": 0.25},
    {"type": "ellipse", "center": [0.5, 0.603], "radii": [0.052, 0.019], "color": [0.80, 0.40, 0.38], "feather": 0.25},
    {"type": "line", "points": [[0.436, 0.590], [0.468, 0.594], [0.5, 0.596], [0.532, 0.594], [0.564, 0.590]],
     "width": 0.007, "color": [0.34, 0.12, 0.12], "feather": 0.009},
    {"type": "ellipse", "center": [0.5, 0.606], "radii": [0.020, 0.006], "color": [1.0, 0.82, 0.80], "opacity": 0.35, "feather": 0.6, "blend": "add"},
    {"type": "ellipse", "center": [0.5, 0.628], "radii": [0.040, 0.012], "color": SKIN_SHADOW, "opacity": 0.35, "feather": 0.9, "blend": "multiply"},
]

# ------------------------------------------------------------------ hair highlights / fringe
layers += [
    {"type": "line", "points": [[0.36, 0.20], [0.42, 0.155], [0.52, 0.14], [0.61, 0.17], [0.655, 0.22]],
     "width": 0.020, "color": HAIR_HI, "opacity": 0.55, "feather": 0.03},
    {"type": "line", "points": [[0.40, 0.245], [0.47, 0.21], [0.55, 0.205]], "width": 0.014, "color": HAIR_HI, "opacity": 0.45, "feather": 0.03},
    {"type": "line", "points": [[0.305, 0.36], [0.292, 0.46], [0.300, 0.55]], "width": 0.012, "color": HAIR_HI, "opacity": 0.45, "feather": 0.03},
    {"type": "line", "points": [[0.695, 0.36], [0.708, 0.46], [0.700, 0.55]], "width": 0.012, "color": HAIR_HI, "opacity": 0.45, "feather": 0.03},
]

# ------------------------------------------------------------------ finishing
layers += [
    {"type": "vignette", "amount": 0.34, "inner": 0.50, "outer": 1.08},
    {"type": "grain", "amount": 0.010, "seed": 7},
]

canvas = {
    "name": "portrait of a face (2D canvas)",
    "width": W, "height": H,
    "background": {"type": "radial", "center": [0.5, 0.36], "radii": [0.95, 0.95],
                   "colors": [[0.30, 0.31, 0.35], [0.10, 0.10, 0.13]]},
    "layers": layers,
}
