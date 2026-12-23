# ZERO-IMAGE scene program — "UNE IMAGE / VAUT MILLE MOTS" (final generation test #2)
# A readable sentence drawn with an exact stroke (stick) typeface: every stroke is a flat quad
# (two triangles) placed with mathematical precision on a dark backdrop; the letters are emissive
# and rendered at high resolution with 2x supersampling. Pure Python + math (sandboxed).

# ------------------------------------------------------------------ glyph definitions
# Each glyph: (advance width, list of polylines in [0..width] x [0..1]).
def ell(cx, cy, rx, ry, a0, a1, n):
    return [[cx + rx * math.cos(a0 + (a1 - a0) * i / n), cy + ry * math.sin(a0 + (a1 - a0) * i / n)] for i in range(n + 1)]

GLYPHS = {
    "U": (0.62, [[[0.05, 1.0], [0.05, 0.30]] + ell(0.31, 0.30, 0.26, 0.30, math.pi, 2.0 * math.pi, 12) + [[0.57, 0.30], [0.57, 1.0]]]),
    "N": (0.62, [[[0.05, 0.0], [0.05, 1.0], [0.57, 0.0], [0.57, 1.0]]]),
    "E": (0.58, [[[0.54, 1.0], [0.05, 1.0], [0.05, 0.0], [0.54, 0.0]], [[0.05, 0.5], [0.44, 0.5]]]),
    "I": (0.26, [[[0.13, 0.0], [0.13, 1.0]], [[0.02, 1.0], [0.24, 1.0]], [[0.02, 0.0], [0.24, 0.0]]]),
    "M": (0.76, [[[0.05, 0.0], [0.05, 1.0], [0.38, 0.42], [0.71, 1.0], [0.71, 0.0]]]),
    "A": (0.66, [[[0.04, 0.0], [0.33, 1.0], [0.62, 0.0]], [[0.15, 0.36], [0.51, 0.36]]]),
    "G": (0.66, [[[0.60, 0.82], [0.48, 1.0], [0.20, 1.0], [0.05, 0.82], [0.05, 0.18], [0.20, 0.0], [0.48, 0.0], [0.60, 0.16], [0.60, 0.46], [0.34, 0.46]]]),
    "V": (0.64, [[[0.04, 1.0], [0.32, 0.0], [0.60, 1.0]]]),
    "T": (0.60, [[[0.02, 1.0], [0.58, 1.0]], [[0.30, 1.0], [0.30, 0.0]]]),
    "L": (0.52, [[[0.05, 1.0], [0.05, 0.0], [0.48, 0.0]]]),
    "O": (0.66, [ell(0.33, 0.5, 0.29, 0.5, 0.0, 2.0 * math.pi, 30)]),
    "S": (0.62, [[[0.56, 0.84], [0.48, 0.97], [0.30, 1.0], [0.14, 0.96], [0.06, 0.82], [0.08, 0.68], [0.20, 0.58],
                  [0.40, 0.50], [0.54, 0.40], [0.58, 0.25], [0.50, 0.08], [0.32, 0.0], [0.14, 0.04], [0.05, 0.17]]]),
    " ": (0.34, []),
}

STROKE = 0.070       # stroke thickness in glyph units (1 unit = letter height)
GAP = 0.225           # gap between glyph boxes


def line_width(text):
    w = 0.0
    for k, ch in enumerate(text):
        w += GLYPHS[ch][0]
        if k < len(text) - 1:
            w += GAP
    return w


def build_mesh(text, x0, y0, z):
    """Return vertices/faces/uvs for a line of text as flat quads facing the camera (-Z)."""
    verts, uvs, faces = [], [], []
    x = x0
    for ch in text:
        gw, strokes = GLYPHS[ch]
        if ch != " ":
            for poly in strokes:
                for i in range(len(poly) - 1):
                    ax, ay = poly[i][0] + x, poly[i][1] + y0
                    bx, by = poly[i + 1][0] + x, poly[i + 1][1] + y0
                    dx, dy = bx - ax, by - ay
                    ln = math.sqrt(dx * dx + dy * dy)
                    if ln < 1e-9:
                        continue
                    ux, uy = dx / ln, dy / ln
                    nx, ny = -uy, ux
                    hw = STROKE * 0.5
                    ex, ey = ux * hw, uy * hw          # square cap extension -> clean joints
                    ax2, ay2 = ax - ex, ay - ey
                    bx2, by2 = bx + ex, by + ey
                    p0 = [ax2 + nx * hw, ay2 + ny * hw, z]
                    p1 = [ax2 - nx * hw, ay2 - ny * hw, z]
                    p2 = [bx2 - nx * hw, by2 - ny * hw, z]
                    p3 = [bx2 + nx * hw, by2 + ny * hw, z]
                    b = len(verts)
                    verts += [p0, p1, p2, p3]
                    uvs += [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
                    faces += [[b, b + 1, b + 2], [b, b + 2, b + 3]]
        x += gw + GAP
    return {"vertices": verts, "faces": faces, "uvs": uvs, "smooth": True}


LINE1 = "UNE IMAGE"
LINE2 = "VAUT MILLE MOTS"
Y1, Y2 = 0.74, -0.76
m1 = build_mesh(LINE1, -line_width(LINE1) / 2.0, Y1, 0.01)
m2 = build_mesh(LINE2, -line_width(LINE2) / 2.0, Y2, 0.0)

scene = {
    "name": "UNE IMAGE VAUT MILLE MOTS",
    "camera": {"position": [0.0, 0.47, 9.1], "target": [0.0, 0.47, 0.0], "fov": 38},
    "environment": {
        "sky": {"zenith": [0.022, 0.028, 0.055], "horizon": [0.075, 0.08, 0.13], "ground": [0.02, 0.02, 0.03],
                "sun_color": [1.0, 0.9, 0.8], "sun_size": 0.02, "sun_glow": 0.0,
                "cloud_cover": 0.0, "cloud_color": [1, 1, 1], "cloud_dark": [0.5, 0.5, 0.5],
                "cloud_scale": 1.0, "cloud_seed": 1.0},
        "ambient": 0.25, "fog_density": 0.0, "fog_color": [0.05, 0.05, 0.08], "exposure": 1.0},
    "lights": [{"type": "directional", "direction": [0.3, -0.6, 0.7], "color": [1.0, 0.95, 0.9], "intensity": 0.6, "shadows": False}],
    "materials": {
        "amber": {"albedo": [0.98, 0.72, 0.30], "emission": [1.0, 0.60, 0.20], "emission_strength": 1.25, "roughness": 0.5},
        "paper": {"albedo": [0.98, 0.95, 0.88], "emission": [1.0, 0.94, 0.82], "emission_strength": 1.15, "roughness": 0.5},
    },
    "objects": [
        {"id": "line1", "type": "mesh", "params": m1, "material": "amber"},
        {"id": "line2", "type": "mesh", "params": m2, "material": "paper"},
    ],
    "post": {"bloom": 0.22, "bloom_threshold": 0.78, "vignette": 0.26, "grain": 0.008, "saturation": 1.0, "contrast": 1.06, "sharpen": 0.25},
    "render": {"width": 1280, "height": 640},
}
