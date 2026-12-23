# ZERO-IMAGE canvas program — "sunset over mountains and a lake" (2D paint layers, LLM instructions).
canvas = {
    "name": "sunset over mountains and a lake (2D canvas)",
    "width": 192, "height": 128,
    "background": {"type": "linear", "p0": [0.5, 0.0], "p1": [0.5, 0.72],
                   "colors": [[0.07, 0.09, 0.30], [0.45, 0.22, 0.42], [0.95, 0.42, 0.22], [1.0, 0.72, 0.36]]},
    "layers": [
        # sun glow and disc
        {"type": "ellipse", "center": [0.50, 0.55], "radii": [0.34, 0.30], "color": [1.0, 0.45, 0.15], "opacity": 0.55, "feather": 1.0, "blend": "add"},
        {"type": "ellipse", "center": [0.50, 0.55], "radii": [0.085, 0.095], "color": [1.0, 0.88, 0.55], "opacity": 0.95, "feather": 0.35, "blend": "add"},
        # clouds
        {"type": "ellipse", "center": [0.22, 0.20], "radii": [0.20, 0.045], "rotation": -6, "color": [0.30, 0.18, 0.34], "opacity": 0.75, "feather": 0.9},
        {"type": "ellipse", "center": [0.72, 0.16], "radii": [0.24, 0.05], "rotation": 4, "color": [0.36, 0.20, 0.34], "opacity": 0.7, "feather": 0.9},
        {"type": "ellipse", "center": [0.62, 0.30], "radii": [0.16, 0.035], "rotation": -3, "color": [0.92, 0.45, 0.32], "opacity": 0.55, "feather": 0.9},
        {"type": "ellipse", "center": [0.30, 0.36], "radii": [0.14, 0.03], "rotation": 3, "color": [0.80, 0.34, 0.30], "opacity": 0.5, "feather": 0.9},
        # far mountains
        {"type": "polygon", "points": [[0.0, 0.66], [0.12, 0.50], [0.24, 0.60], [0.38, 0.44], [0.52, 0.62], [0.66, 0.47], [0.80, 0.61], [0.92, 0.52], [1.0, 0.64], [1.0, 0.72], [0.0, 0.72]],
         "color": [0.28, 0.19, 0.34], "feather": 0.012},
        # near mountains
        {"type": "polygon", "points": [[0.0, 0.70], [0.16, 0.58], [0.30, 0.68], [0.44, 0.56], [0.58, 0.70], [0.74, 0.60], [0.88, 0.69], [1.0, 0.62], [1.0, 0.74], [0.0, 0.74]],
         "color": [0.13, 0.09, 0.19], "feather": 0.01},
        # lake
        {"type": "rect", "center": [0.5, 0.86], "size": [1.0, 0.26], "color": [0.10, 0.09, 0.22], "feather": 0.01},
        # sun reflection on the water
        {"type": "ellipse", "center": [0.50, 0.80], "radii": [0.11, 0.035], "color": [1.0, 0.68, 0.32], "opacity": 0.8, "feather": 0.8, "blend": "add"},
        {"type": "ellipse", "center": [0.50, 0.87], "radii": [0.07, 0.022], "color": [1.0, 0.55, 0.25], "opacity": 0.6, "feather": 0.8, "blend": "add"},
        {"type": "line", "points": [[0.30, 0.84], [0.42, 0.84]], "width": 0.010, "color": [0.95, 0.60, 0.32], "opacity": 0.45, "feather": 0.6, "blend": "add"},
        {"type": "line", "points": [[0.58, 0.90], [0.72, 0.90]], "width": 0.010, "color": [0.90, 0.52, 0.30], "opacity": 0.4, "feather": 0.6, "blend": "add"},
        # foreground bank
        {"type": "ellipse", "center": [0.10, 0.99], "radii": [0.30, 0.07], "color": [0.05, 0.05, 0.07], "feather": 0.5},
        {"type": "ellipse", "center": [0.90, 1.00], "radii": [0.28, 0.06], "color": [0.05, 0.05, 0.07], "feather": 0.5},
        {"type": "vignette", "amount": 0.30, "inner": 0.5, "outer": 1.05},
        {"type": "grain", "amount": 0.010, "seed": 11},
    ],
}
