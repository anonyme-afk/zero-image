# ZERO-IMAGE canvas program — "a red apple" drawn with 2D paint layers (LLM instructions).
# No photo goes in: this program is the LLM's visual plan; the engine rasterises it to a target
# image and the gradient-descent blob painter then learns that target from noise.
canvas = {
    "name": "red apple (2D canvas)",
    "width": 160, "height": 160,
    "background": {"type": "radial", "center": [0.5, 0.42], "radii": [0.95, 0.95],
                   "colors": [[0.16, 0.13, 0.12], [0.035, 0.03, 0.04]]},
    "layers": [
        # table surface
        {"type": "ellipse", "center": [0.5, 0.90], "radii": [0.75, 0.16], "color": [0.30, 0.19, 0.10], "opacity": 0.85, "feather": 0.8},
        # contact shadow under the apple
        {"type": "ellipse", "center": [0.52, 0.83], "radii": [0.26, 0.06], "color": [0.03, 0.02, 0.02], "opacity": 0.85, "feather": 0.7},
        # apple body
        {"type": "ellipse", "center": [0.50, 0.555], "radii": [0.265, 0.255], "color": [0.74, 0.095, 0.06], "feather": 0.05},
        # darker right / lower side (multiply)
        {"type": "ellipse", "center": [0.60, 0.60], "radii": [0.16, 0.20], "rotation": -20, "color": [0.42, 0.04, 0.05], "opacity": 0.55, "feather": 0.75, "blend": "multiply"},
        # bottom occlusion
        {"type": "ellipse", "center": [0.50, 0.70], "radii": [0.22, 0.11], "color": [0.30, 0.02, 0.02], "opacity": 0.6, "feather": 0.7, "blend": "multiply"},
        # warm blush on the lit side
        {"type": "ellipse", "center": [0.42, 0.51], "radii": [0.10, 0.15], "rotation": 15, "color": [1.0, 0.45, 0.16], "opacity": 0.5, "feather": 0.85, "blend": "screen"},
        # top dimple
        {"type": "ellipse", "center": [0.50, 0.345], "radii": [0.07, 0.032], "color": [0.32, 0.03, 0.03], "opacity": 0.75, "feather": 0.6, "blend": "multiply"},
        # stem
        {"type": "line", "points": [[0.50, 0.33], [0.508, 0.275], [0.525, 0.215], [0.55, 0.185]], "width": 0.024, "color": [0.30, 0.18, 0.07], "feather": 0.15},
        # leaf
        {"type": "ellipse", "center": [0.615, 0.215], "radii": [0.095, 0.036], "rotation": -24, "color": [0.17, 0.44, 0.13], "feather": 0.12},
        {"type": "line", "points": [[0.53, 0.24], [0.69, 0.19]], "width": 0.007, "color": [0.38, 0.62, 0.28], "opacity": 0.85, "feather": 0.1},
        # glossy highlights
        {"type": "ellipse", "center": [0.405, 0.45], "radii": [0.040, 0.058], "rotation": -28, "color": [1.0, 0.93, 0.84], "opacity": 0.85, "feather": 0.45, "blend": "add"},
        {"type": "ellipse", "center": [0.435, 0.415], "radii": [0.016, 0.022], "color": [1.0, 0.97, 0.92], "opacity": 0.85, "feather": 0.55, "blend": "add"},
        {"type": "vignette", "amount": 0.32, "inner": 0.5, "outer": 1.05},
        {"type": "grain", "amount": 0.012, "seed": 5},
    ],
}
