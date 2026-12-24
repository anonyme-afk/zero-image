"""Procedural construction library exposed to paint programs (as Python source).

These are *general, parameterised construction systems*, not image templates: each helper
builds geometry from the paint API (fill / ellipse / polygon / line / dots / blob / glow / text
/ layer_*).  The connected LLM can call them, combine them, override their parameters, or ignore
them and write its own construction code with the low-level API.

The source below is concatenated after ``PAINT_PRELUDE`` and executed inside the restricted
sandbox (no imports, no dunder names, no attribute starting with ``_``).
"""

PAINT_LIBRARY = r'''

# =====================================================================================
#  PROCEDURAL CONSTRUCTION LIBRARY  (general, parameterised systems)
# =====================================================================================

def _add3(c, d):
    return [c[0] + d[0], c[1] + d[1], c[2] + d[2]]

def _mul3(c, k):
    return [c[0] * k, c[1] * k, c[2] * k]

def _shade(c, k):
    if k >= 0:
        return [c[0] + (1.0 - c[0]) * k, c[1] + (1.0 - c[1]) * k, c[2] + (1.0 - c[2]) * k]
    return [c[0] * (1.0 + k), c[1] * (1.0 + k), c[2] * (1.0 + k)]

def _crandom(gen, palette):
    return palette[int(gen() * len(palette)) % len(palette)]

# --------------------------------------------------------------------------- atmosphere
def sky(hour=12.0, weather="clear", horizon=0.62):
    if weather == "storm":
        stops = [[0.0, [0.09, 0.10, 0.13]], [0.55, [0.20, 0.22, 0.27]], [1.0, [0.42, 0.42, 0.45]]]
    elif hour < 5.0 or hour >= 21.0:
        stops = [[0.0, [0.01, 0.02, 0.07]], [0.6, [0.03, 0.05, 0.14]], [1.0, [0.10, 0.11, 0.22]]]
    elif hour < 8.0:
        stops = [[0.0, [0.12, 0.16, 0.38]], [0.5, [0.72, 0.42, 0.40]], [1.0, [1.0, 0.72, 0.45]]]
    elif hour < 17.5:
        stops = [[0.0, [0.10, 0.28, 0.62]], [0.55, [0.42, 0.62, 0.86]], [1.0, [0.82, 0.87, 0.92]]]
    elif hour < 20.0:
        stops = [[0.0, [0.07, 0.09, 0.28]], [0.45, [0.48, 0.24, 0.36]], [0.78, [0.97, 0.55, 0.26]], [1.0, [1.0, 0.78, 0.42]]]
    else:
        stops = [[0.0, [0.02, 0.03, 0.10]], [1.0, [0.16, 0.12, 0.22]]]
    fill("linear", stops=stops, p0=[0.5, 0.0], p1=[0.5, 1.0])

def sun(x, y, r=0.05, color=None, glow_strength=0.55, halo=0.32):
    if color is None:
        color = [1.0, 0.90, 0.68]
    glow(x, y, r * (1.0 + halo * 4.0), color, strength=glow_strength)
    glow(x, y, r * 2.2, color, strength=0.5)
    ellipse(x, y, r, r * ASPECT, _shade(color, 0.35), soft=r * 0.12)

def moon(x, y, r=0.04, color=None, phase=0.35):
    if color is None:
        color = [0.90, 0.93, 1.0]
    glow(x, y, r * 5.0, color, strength=0.18)
    ellipse(x, y, r, r * ASPECT, color, soft=r * 0.08)
    if phase > 0.05:
        ellipse(x + r * phase * 0.9, y - r * 0.15 * ASPECT, r * 0.92, r * 0.92 * ASPECT,
                [0.02, 0.03, 0.09], soft=r * 0.25)

def stars(count=90, seed=1, y_max=0.55, size=0.0022, color=None, brightness=1.0):
    if color is None:
        color = [0.95, 0.96, 1.0]
    g = rng(seed)
    pts = []
    for i in range(int(count)):
        x = g()
        y = g() * y_max
        r = size * (0.35 + g() * g() * 1.4)
        b = brightness * (0.35 + g() * 0.65)
        pts.append([x, y, r, b])
    for p in pts:
        col = _mul3(color, p[3])
        ellipse(p[0], p[1], p[2], p[2] * ASPECT, col, soft=p[2] * 0.35)

def clouds(count=5, seed=1, y0=0.08, y1=0.38, color=None, opacity=0.45, scale=1.0, dark=False):
    if color is None:
        color = [0.72, 0.74, 0.82] if dark else [1.0, 0.98, 0.95]
    g = rng(seed)
    for i in range(int(count)):
        cx = g()
        cy = y0 + g() * max(0.0, y1 - y0)
        cw = (0.07 + g() * 0.09) * scale
        ch = cw * ASPECT * 0.30
        layer_begin(opacity=opacity, blur=cw * 0.10, blend="normal")
        n = 4 + int(g() * 4)
        for k in range(n):
            ox = (g() - 0.5) * cw * 2.4
            oy = (g() - 0.5) * ch * 1.2
            rr = cw * (0.35 + g() * 0.55)
            ellipse(cx + ox, cy + oy, rr, rr * ASPECT * 0.62, _shade(color, (g() - 0.6) * 0.25))
        layer_end()

def fog(y0=0.55, y1=0.95, color=None, strength=0.35):
    if color is None:
        color = [0.80, 0.82, 0.86]
    layer_begin(opacity=strength, blur=0.01, blend="normal")
    rect(0.5, (y0 + y1) * 0.5, 1.2, (y1 - y0), color)
    layer_end()

def rain(count=140, seed=1, angle=12.0, color=None, opacity=0.28, length=0.035):
    if color is None:
        color = [0.72, 0.80, 0.95]
    g = rng(seed)
    dx = math.sin(angle * math.pi / 180.0) * length
    dy = math.cos(angle * math.pi / 180.0) * length
    layer_begin(opacity=opacity, blur=0.0008, blend="normal")
    for i in range(int(count)):
        x = g()
        y = g()
        line([[x, y], [x + dx, y + dy]], 0.0016, color)
    layer_end()

def snow(count=120, seed=1, color=None, size=0.003, opacity=0.8):
    if color is None:
        color = [1.0, 1.0, 1.0]
    g = rng(seed)
    layer_begin(opacity=opacity, blur=0.0008, blend="normal")
    for i in range(int(count)):
        x = g()
        y = g()
        r = size * (0.4 + g() * 1.3)
        ellipse(x, y, r, r * ASPECT, color)
    layer_end()

# --------------------------------------------------------------------------- terrain
def _ridge_points(y, amp, seed, n=36, roughness=1.0, x0=0.0, x1=1.0, sharp=0.0):
    g = rng(seed)
    pts = []
    for i in range(n + 1):
        t = i / n
        x = x0 + (x1 - x0) * t
        w = (g() - 0.5) * 2.0
        if sharp > 0.0:
            w = -abs(w) * sharp + w * (1.0 - sharp)
        yv = y - amp * w * (0.45 + 0.55 * math.sin(t * math.pi * 3.1 + seed) ** 2 * 0.5 + 0.3)
        pts.append([x, yv])
    return pts

def ridge(y=0.62, amp=0.05, seed=1, color=None, n=36, soft=0.003, bottom=1.08, roughness=1.0, x0=0.0, x1=1.0):
    if color is None:
        color = [0.10, 0.10, 0.15]
    pts = _ridge_points(y, amp, seed, n, roughness, x0, x1)
    pts = [[x0, bottom]] + pts + [[x1, bottom]]
    polygon(pts, color, soft=soft)

def peaks(y=0.58, amp=0.18, seed=1, color=None, snow=None, count=4, x0=0.0, x1=1.0, soft=0.002):
    if color is None:
        color = [0.16, 0.15, 0.22]
    g = rng(seed)
    base = []
    for i in range(count + 1):
        t = i / count
        x = x0 + (x1 - x0) * t
        if i == 0 or i == count:
            base.append([x, y])
        else:
            base.append([x, y - amp * (0.45 + 0.55 * g())])
    pts = [[x0, 1.08]] + base + [[x1, 1.08]]
    polygon(pts, color, soft=soft)
    if snow is not None:
        for i in range(1, len(base) - 1):
            px, py = base[i]
            w = (x1 - x0) / count * 0.32
            h = amp * 0.28
            polygon([[px - w, py + h * 0.45], [px, py - h * 0.15], [px + w, py + h * 0.45],
                     [px + w * 0.5, py + h * 0.6], [px + w * 0.15, py + h * 0.38], [px - w * 0.2, py + h * 0.62],
                     [px - w * 0.55, py + h * 0.45]], snow, soft=soft * 1.5)

def ground(y=0.72, color=None, seed=1, texture=0.05, bottom=1.08, soft=0.004, x0=0.0, x1=1.0):
    if color is None:
        color = [0.16, 0.20, 0.12]
    pts = _ridge_points(y, 0.012, seed, 24, 1.0, x0, x1)
    pts = [[x0, bottom]] + pts + [[x1, bottom]]
    polygon(pts, color, soft=soft)
    if texture > 0.0:
        layer_begin(opacity=1.0, blend="normal", mask=mask_polygon(pts))
        noise(scale=8.0, octaves=4, amount=texture, seed=seed + 3.0, mode="multiply")
        layer_end()

def water(y=0.68, deep=None, shallow=None, seed=1, ripples=16, glitter_x=None, glitter_color=None, horizon=None):
    if deep is None:
        deep = [0.02, 0.06, 0.12]
    if shallow is None:
        shallow = [0.06, 0.18, 0.24]
    if glitter_color is None:
        glitter_color = [1.0, 0.82, 0.5]
    top = y if horizon is None else horizon
    layer_begin(opacity=1.0, blend="normal", mask=mask_rect(0.5, (top + 1.0) * 0.5, 1.2, max(0.02, 1.0 - top) * 1.02, soft=0.0015))
    fill("linear", stops=[[0.0, shallow], [0.35, mix(shallow, deep, 0.6)], [1.0, deep]],
         p0=[0.5, top], p1=[0.5, 1.0])
    layer_end()
    # horizon light line
    layer_begin(opacity=0.55, blur=0.004, blend="screen")
    line([[0.0, top], [1.0, top]], 0.004, mix(shallow, [1.0, 1.0, 1.0], 0.5))
    layer_end()
    g = rng(seed)
    layer_begin(opacity=0.55, blur=0.002, blend="screen")
    for k in range(int(ripples)):
        t = (k + 1.0) / (ripples + 1.0)
        yy = top + (1.0 - top) * (t ** 1.35)
        w = 0.05 + t * 0.30 + g() * 0.05
        cx = 0.5 + (g() - 0.5) * 0.5 * t
        col = mix(deep, shallow, 0.5 + 0.5 * g())
        line([[cx - w, yy], [cx + w, yy + (g() - 0.5) * 0.004]], 0.002 + 0.002 * t, col)
    layer_end()
    if glitter_x is not None:
        layer_begin(opacity=0.75, blur=0.002, blend="screen")
        for k in range(26):
            t = g()
            yy = top + (1.0 - top) * (t ** 1.6)
            w = (0.005 + 0.06 * t) * (0.4 + g())
            cx = glitter_x + (g() - 0.5) * 0.06 * (0.3 + t * 3.0)
            line([[cx - w, yy], [cx + w, yy]], 0.0035 + 0.004 * t, glitter_color)
        layer_end()

def grass(y=0.80, count=120, seed=1, color=None, h=0.035, x0=0.0, x1=1.0, opacity=0.85):
    if color is None:
        color = [0.14, 0.30, 0.12]
    g = rng(seed)
    layer_begin(opacity=opacity, blur=0.0008, blend="normal")
    for i in range(int(count)):
        x = x0 + g() * (x1 - x0)
        hh = h * (0.5 + g())
        bend = (g() - 0.5) * 0.02
        col = _shade(color, (g() - 0.45) * 0.35)
        line([[x, y + g() * 0.02], [x + bend * 0.5, y - hh * 0.5], [x + bend, y - hh]], 0.0032, col)
    layer_end()

def rocks(count=5, seed=1, y=0.8, color=None, size=0.04, x0=0.0, x1=1.0):
    if color is None:
        color = [0.30, 0.30, 0.33]
    g = rng(seed)
    for i in range(int(count)):
        cx = x0 + g() * (x1 - x0)
        cy = y + (g() - 0.5) * 0.02
        s = size * (0.5 + g())
        pts = []
        n = 7
        for k in range(n):
            a = 2.0 * math.pi * k / n
            rr = s * (0.65 + g() * 0.5)
            pts.append([cx + rr * math.cos(a), cy + rr * ASPECT * 0.7 * math.sin(a)])
        col = _shade(color, (g() - 0.5) * 0.3)
        polygon(pts, col, soft=s * 0.06)
        ellipse(cx - s * 0.2, cy - s * ASPECT * 0.25, s * 0.35, s * ASPECT * 0.2, _shade(col, 0.22), soft=s * 0.12)

# --------------------------------------------------------------------------- vegetation
def tree(x, y, h=0.25, trunk=None, leaf=None, style="round", seed=1, lean=0.0, detail=1.0):
    if trunk is None:
        trunk = [0.22, 0.14, 0.08]
    if leaf is None:
        leaf = [0.10, 0.30, 0.12]
    g = rng(seed)
    tw = h * 0.09
    top_x = x + lean * h * 0.6
    top_y = y - h * 0.55
    line([[x, y], [x + lean * h * 0.25, y - h * 0.25], [top_x, top_y]], tw, trunk)
    # branches
    line([[top_x, top_y + h * 0.1], [top_x - h * 0.18, top_y - h * 0.08]], tw * 0.55, trunk)
    line([[top_x, top_y + h * 0.06], [top_x + h * 0.18, top_y - h * 0.12]], tw * 0.55, trunk)
    if style == "pine":
        for k in range(4):
            t = k / 3.0
            cy = y - h * (0.35 + 0.55 * t)
            w = h * (0.32 - 0.22 * t)
            col = _shade(leaf, -0.15 + 0.25 * t)
            polygon([[top_x - w, cy], [top_x + w, cy], [top_x, cy - h * 0.28]], col, soft=h * 0.012)
    elif style == "palm":
        for k in range(7):
            a = -160.0 + k * 23.0
            rad = a * math.pi / 180.0
            ex = top_x + math.cos(rad) * h * 0.45
            ey = top_y + math.sin(rad) * h * 0.45 * ASPECT * 0.8 + h * 0.15
            mx = top_x + math.cos(rad) * h * 0.26
            my = top_y + math.sin(rad) * h * 0.26 - h * 0.1
            line(smooth([[top_x, top_y], [mx, my], [ex, ey]], 5), tw * 0.5, _shade(leaf, (g() - 0.4) * 0.3))
    else:
        n = int(6 + 5 * detail)
        for k in range(n):
            ox = (g() - 0.5) * h * 0.62
            oy = (g() - 0.5) * h * 0.5
            rr = h * (0.16 + g() * 0.16)
            col = _shade(leaf, (g() - 0.55) * 0.5)
            ellipse(top_x + ox, top_y - h * 0.08 + oy, rr, rr * ASPECT, col, soft=rr * 0.25)

def forest(count=8, seed=1, y=0.76, h=0.26, x0=0.0, x1=1.0, trunk=None, leaf=None, style="round", scale=1.0):
    g = rng(seed)
    items = []
    for i in range(int(count)):
        t = (i + 0.5) / max(1, count)
        x = x0 + (x1 - x0) * (t + (g() - 0.5) * 0.5 / max(1, count))
        hh = h * scale * (0.6 + g() * 0.7)
        items.append([hh, x])
    items.sort()
    for hh, x in items:
        yy = y + (h - hh) * 0.0
        tree(x, yy, hh, trunk, leaf, style, seed + x * 97.0)

# --------------------------------------------------------------------------- architecture
def city(count=12, seed=1, y=0.78, color=None, lit=True, win_color=None, height=0.30, x0=0.0, x1=1.0, windows=1.0):
    if color is None:
        color = [0.05, 0.06, 0.10]
    if win_color is None:
        win_color = [1.0, 0.84, 0.45]
    g = rng(seed)
    x = x0
    span = (x1 - x0) / max(1, count)
    for i in range(int(count)):
        w = span * (0.7 + g() * 0.5)
        hh = height * (0.35 + g() * 0.9)
        cx = x + w * 0.5
        top = y - hh
        col = _shade(color, (g() - 0.5) * 0.25)
        rect(cx, top + hh * 0.5 + 0.02, w, hh + 0.04, col, soft=0.0015)
        # rooftop detail
        if g() > 0.55:
            line([[cx, top], [cx, top - hh * 0.12]], w * 0.05, col)
        if lit and windows > 0.0:
            cols = max(2, int(w * 60))
            rows = max(2, int(hh * 40))
            for r in range(rows):
                for c in range(cols):
                    if g() < 0.30 * windows:
                        wx = x + w * (c + 0.5) / cols
                        wy = top + hh * (r + 0.5) / rows
                        ww = w / cols * 0.30
                        wh = hh / rows * 0.32
                        rect(wx, wy, ww, wh, _shade(win_color, (g() - 0.5) * 0.3), soft=0.0008, opacity=0.9)
        x += w + span * (0.02 + g() * 0.08)

def house(x, y, s=0.2, wall=None, roof=None, windows=2, door=True, chimney=True):
    if wall is None:
        wall = [0.80, 0.76, 0.66]
    if roof is None:
        roof = [0.45, 0.18, 0.14]
    w = s * 1.3
    hh = s
    rect(x, y - hh * 0.5, w, hh, wall, soft=0.0015)
    polygon([[x - w * 0.58, y - hh], [x, y - hh - s * 0.55], [x + w * 0.58, y - hh]], roof, soft=0.0015)
    if chimney:
        rect(x + w * 0.25, y - hh - s * 0.28, s * 0.10, s * 0.30, _shade(wall, -0.25))
    if door:
        rect(x - w * 0.18, y - hh * 0.28, w * 0.14, hh * 0.55, _shade(roof, -0.1))
    for k in range(int(windows)):
        wx = x + w * (0.12 + 0.28 * k)
        wy = y - hh * 0.62
        rect(wx, wy, w * 0.16, hh * 0.22, [0.55, 0.72, 0.85], soft=0.001)
        line([[wx - w * 0.08, wy], [wx + w * 0.08, wy]], 0.0025, _shade(wall, -0.3))
        line([[wx, wy - hh * 0.11], [wx, wy + hh * 0.11]], 0.0025, _shade(wall, -0.3))

def castle(x, y, s=0.3, color=None, roof=None, towers=3):
    if color is None:
        color = [0.56, 0.54, 0.52]
    if roof is None:
        roof = [0.38, 0.16, 0.16]
    w = s * 2.2
    hh = s * 0.8
    rect(x, y - hh * 0.5, w, hh, color, soft=0.0015)
    # battlements
    nb = int(9)
    for k in range(nb):
        bx = x - w * 0.5 + w * (k + 0.5) / nb
        rect(bx, y - hh - s * 0.06, w / nb * 0.55, s * 0.12, color)
    # gate
    ellipse(x, y - hh * 0.22, w * 0.06, s * 0.22 * ASPECT * (1.0 / max(0.2, ASPECT)) * 0.6, [0.08, 0.06, 0.07])
    for k in range(int(towers)):
        tx = x - w * 0.5 + w * k / max(1, towers - 1)
        tw = s * 0.34
        th = s * (1.0 + 0.35 * (k % 2))
        rect(tx, y - hh - th * 0.5, tw, th, _shade(color, 0.06), soft=0.0015)
        polygon([[tx - tw * 0.62, y - hh - th], [tx, y - hh - th - s * 0.42], [tx + tw * 0.62, y - hh - th]], roof)
        for w2 in range(2):
            rect(tx, y - hh - th * (0.35 + 0.4 * w2), tw * 0.22, th * 0.12, [0.07, 0.06, 0.08])

# --------------------------------------------------------------------------- figures & animals
def figure(x, y, h=0.3, color=None, pose="stand", seed=0):
    if color is None:
        color = [0.06, 0.06, 0.08]
    hw = h * 0.11
    head_r = h * 0.085
    hy = y - h + head_r
    ellipse(x, hy, head_r, head_r * ASPECT, color)
    # neck
    rect(x, hy + head_r * 1.05, hw * 0.45, h * 0.05, color)
    # torso
    polygon([[x - hw, y - h * 0.82], [x + hw, y - h * 0.82], [x + hw * 1.15, y - h * 0.36], [x - hw * 1.15, y - h * 0.36]], color, soft=h * 0.006)
    # legs
    if pose == "walk":
        line([[x - hw * 0.55, y - h * 0.38], [x - hw * 0.95, y - h * 0.02]], hw * 0.55, color)
        line([[x + hw * 0.55, y - h * 0.38], [x + hw * 1.25, y - h * 0.05]], hw * 0.55, color)
    else:
        line([[x - hw * 0.5, y - h * 0.38], [x - hw * 0.55, y]], hw * 0.55, color)
        line([[x + hw * 0.5, y - h * 0.38], [x + hw * 0.55, y]], hw * 0.55, color)
    # arms
    line([[x - hw * 0.95, y - h * 0.78], [x - hw * 1.35, y - h * 0.46]], hw * 0.42, color)
    line([[x + hw * 0.95, y - h * 0.78], [x + hw * 1.35, y - h * 0.46]], hw * 0.42, color)

def bust(cx=0.5, cy=0.55, s=0.30, skin=None, hair=None, cloth=None, eyes=None, lips=None, hairstyle="long", gender="neutral"):
    """Stylised portrait bust: shoulders, neck, head, hair mass, eyes, brows, nose, lips."""
    if skin is None:
        skin = [0.78, 0.58, 0.46]
    if hair is None:
        hair = [0.16, 0.10, 0.07]
    if cloth is None:
        cloth = [0.16, 0.20, 0.30]
    if eyes is None:
        eyes = [0.18, 0.12, 0.08]
    if lips is None:
        lips = [0.55, 0.22, 0.22]
    hr = s * 0.50
    hy = cy - s * 0.42
    # shoulders / clothing
    polygon(smooth([[cx - s * 1.05, cy + s * 1.30], [cx - s * 0.95, cy + s * 0.55], [cx - s * 0.38, cy + s * 0.18],
                    [cx, cy + s * 0.10], [cx + s * 0.38, cy + s * 0.18], [cx + s * 0.95, cy + s * 0.55],
                    [cx + s * 1.05, cy + s * 1.30]], 8), cloth, soft=s * 0.02)
    # neck
    rect(cx, cy + s * 0.05, s * 0.26, s * 0.40, _shade(skin, -0.12), radius=s * 0.08, soft=s * 0.012)
    # hair back
    if hairstyle == "long":
        ellipse(cx, hy + s * 0.28, hr * 1.12, hr * 1.42 * ASPECT, hair, soft=hr * 0.06)
    elif hairstyle == "bun":
        ellipse(cx, hy - hr * 0.95, hr * 0.42, hr * 0.42 * ASPECT, hair, soft=hr * 0.05)
    # head
    ellipse(cx, hy, hr, hr * 1.20 * ASPECT, skin, soft=hr * 0.035)
    # jaw shading
    ellipse(cx, hy + hr * 0.55 * ASPECT, hr * 0.72, hr * 0.62 * ASPECT, _shade(skin, -0.10), soft=hr * 0.22, opacity=0.55)
    # hair top
    if hairstyle != "bald":
        ellipse(cx, hy - hr * 0.48 * ASPECT, hr * 0.98, hr * 0.70 * ASPECT, hair, soft=hr * 0.05)
        polygon([[cx - hr * 0.98, hy - hr * 0.42 * ASPECT], [cx - hr * 0.86, hy - hr * 0.02 * ASPECT],
                 [cx - hr * 0.70, hy - hr * 0.55 * ASPECT]], hair, soft=hr * 0.03)
        polygon([[cx + hr * 0.98, hy - hr * 0.42 * ASPECT], [cx + hr * 0.86, hy - hr * 0.02 * ASPECT],
                 [cx + hr * 0.70, hy - hr * 0.55 * ASPECT]], hair, soft=hr * 0.03)
    # eyes
    ey = hy - hr * 0.02 * ASPECT
    for sgn in (-1.0, 1.0):
        ex = cx + sgn * hr * 0.36
        ellipse(ex, ey, hr * 0.15, hr * 0.085 * ASPECT, [0.95, 0.93, 0.90], soft=hr * 0.02)
        ellipse(ex, ey, hr * 0.07, hr * 0.07 * ASPECT, eyes, soft=hr * 0.012)
        ellipse(ex - hr * 0.02, ey - hr * 0.02 * ASPECT, hr * 0.018, hr * 0.018 * ASPECT, [1, 1, 1], soft=hr * 0.004)
        # brow
        line([[ex - hr * 0.17, ey - hr * 0.14 * ASPECT], [ex, ey - hr * 0.19 * ASPECT], [ex + hr * 0.17, ey - hr * 0.15 * ASPECT]],
             hr * 0.035, _shade(hair, -0.1), soft=hr * 0.012)
        # upper lid
        line([[ex - hr * 0.15, ey - hr * 0.05 * ASPECT], [ex, ey - hr * 0.10 * ASPECT], [ex + hr * 0.15, ey - hr * 0.05 * ASPECT]],
             hr * 0.022, _shade(skin, -0.45), soft=hr * 0.008)
    # nose
    line([[cx, ey + hr * 0.10 * ASPECT], [cx - hr * 0.06, ey + hr * 0.36 * ASPECT]], hr * 0.028, _shade(skin, -0.22), soft=hr * 0.012)
    ellipse(cx, ey + hr * 0.38 * ASPECT, hr * 0.085, hr * 0.05 * ASPECT, _shade(skin, -0.16), soft=hr * 0.03)
    # lips
    ly = ey + hr * 0.62 * ASPECT
    ellipse(cx, ly, hr * 0.22, hr * 0.075 * ASPECT, lips, soft=hr * 0.02)
    ellipse(cx, ly + hr * 0.035 * ASPECT, hr * 0.19, hr * 0.055 * ASPECT, _shade(lips, 0.12), soft=hr * 0.02)
    # highlights
    ellipse(cx - hr * 0.28, hy - hr * 0.36 * ASPECT, hr * 0.22, hr * 0.16 * ASPECT, _shade(skin, 0.28), soft=hr * 0.12, opacity=0.5)

def quadruped(x, y, s=0.22, color=None, kind="dog", facing=1.0, seed=1, running=False):
    """Generic four-legged animal built from ellipses/lines; kind: dog, cat, horse, cow, wolf."""
    if color is None:
        color = [0.36, 0.24, 0.14]
    g = rng(seed)
    f = float(facing)
    body_len = s * (1.35 if kind in ("dog", "wolf") else 1.55 if kind == "horse" else 1.25)
    body_h = s * (0.46 if kind in ("dog", "wolf") else 0.42 if kind == "cat" else 0.55 if kind == "horse" else 0.5)
    leg = s * (0.55 if kind == "horse" else 0.42 if kind in ("dog", "wolf") else 0.30)
    by = y - leg - body_h * 0.35
    # legs (back pair first)
    for sx in (-0.36, 0.30):
        lx = x + sx * body_len
        if running:
            line([[lx, by + body_h * 0.15], [lx - f * s * 0.10, by + leg * 0.55], [lx + f * s * 0.10, y]], s * 0.09, _shade(color, -0.25))
        else:
            line([[lx, by + body_h * 0.15], [lx, y]], s * 0.09, _shade(color, -0.2))
    # body
    ellipse(x, by, body_len * 0.55, body_h * 0.62 * ASPECT, color, soft=s * 0.02)
    # chest lighter
    ellipse(x + f * body_len * 0.28, by + body_h * 0.05, body_len * 0.24, body_h * 0.45 * ASPECT, _shade(color, 0.18), soft=s * 0.06, opacity=0.6)
    # neck + head
    nx = x + f * body_len * 0.48
    ny = by - body_h * 0.28
    if kind == "horse":
        hx = nx + f * s * 0.26
        hy = ny - s * 0.34
        line([[nx, ny + s * 0.05], [hx, hy]], s * 0.15, color)
        polygon([[hx - f * s * 0.16, hy - s * 0.10], [hx + f * s * 0.28, hy + s * 0.12], [hx + f * s * 0.20, hy + s * 0.24],
                 [hx - f * s * 0.16, hy + s * 0.10]], color, soft=s * 0.02)
        # ears + mane
        polygon([[hx - f * s * 0.06, hy - s * 0.10], [hx - f * s * 0.02, hy - s * 0.26], [hx + f * s * 0.06, hy - s * 0.12]], color)
        line([[nx, ny - s * 0.02], [hx - f * s * 0.1, hy - s * 0.12]], s * 0.05, _shade(color, -0.35))
    else:
        hx = nx + f * s * 0.16
        hy = ny - s * 0.18
        hr = s * (0.24 if kind in ("dog", "wolf") else 0.20)
        ellipse(hx, hy, hr, hr * 0.85 * ASPECT, color, soft=s * 0.02)
        # snout
        ellipse(hx + f * hr * 0.85, hy + hr * 0.30 * ASPECT, hr * 0.55, hr * 0.38 * ASPECT, _shade(color, 0.12), soft=s * 0.015)
        ellipse(hx + f * hr * 1.28, hy + hr * 0.24 * ASPECT, hr * 0.14, hr * 0.11 * ASPECT, [0.05, 0.04, 0.04])
        # ears
        if kind == "cat":
            polygon([[hx - f * hr * 0.55, hy - hr * 0.55], [hx - f * hr * 0.62, hy - hr * 1.25], [hx - f * hr * 0.1, hy - hr * 0.75]], color)
            polygon([[hx + f * hr * 0.25, hy - hr * 0.75], [hx + f * hr * 0.45, hy - hr * 1.25], [hx + f * hr * 0.8, hy - hr * 0.6]], color)
        else:
            ellipse(hx - hr * 0.62, hy - hr * 0.55 * ASPECT, hr * 0.28, hr * 0.45 * ASPECT, _shade(color, -0.2), angle=-f * 20.0, soft=s * 0.012)
            ellipse(hx + hr * 0.50, hy - hr * 0.60 * ASPECT, hr * 0.24, hr * 0.42 * ASPECT, _shade(color, -0.25), angle=f * 15.0, soft=s * 0.012)
        # eye
        ellipse(hx + f * hr * 0.36, hy - hr * 0.10 * ASPECT, hr * 0.09, hr * 0.09 * ASPECT, [0.05, 0.04, 0.03])
        ellipse(hx + f * hr * 0.38, hy - hr * 0.12 * ASPECT, hr * 0.03, hr * 0.03 * ASPECT, [1, 1, 1])
    # tail
    tx = x - f * body_len * 0.52
    if kind == "cat":
        line(smooth([[tx, by - body_h * 0.1], [tx - f * s * 0.16, by - body_h * 0.55], [tx - f * s * 0.05, by - body_h * 0.95]], 5), s * 0.055, _shade(color, -0.15))
    elif kind == "horse":
        line(smooth([[tx, by - body_h * 0.2], [tx - f * s * 0.20, by + body_h * 0.1], [tx - f * s * 0.18, by + body_h * 0.55]], 5), s * 0.06, _shade(color, -0.3))
    else:
        line(smooth([[tx, by - body_h * 0.1], [tx - f * s * 0.22, by - body_h * 0.55]], 4), s * 0.06, _shade(color, -0.1))

def bird(x, y, s=0.05, color=None, flap=0.0):
    if color is None:
        color = [0.08, 0.08, 0.10]
    w = s
    polygon([[x - w, y - flap * w * 0.5], [x, y + w * 0.12], [x - w * 0.3, y + w * 0.28]], color)
    polygon([[x + w, y - flap * w * 0.5], [x, y + w * 0.12], [x + w * 0.3, y + w * 0.28]], color)

def fish(x, y, s=0.12, color=None, facing=1.0, tail=True, fins=True, belly=None):
    if color is None:
        color = [0.30, 0.45, 0.55]
    if belly is None:
        belly = _shade(color, 0.35)
    f = float(facing)
    # body
    ellipse(x, y, s * 0.55, s * 0.26 * ASPECT, color, soft=s * 0.02)
    ellipse(x + f * s * 0.04, y + s * 0.07 * ASPECT, s * 0.42, s * 0.12 * ASPECT, belly, soft=s * 0.03, opacity=0.75)
    # head
    ellipse(x + f * s * 0.42, y - s * 0.01 * ASPECT, s * 0.20, s * 0.19 * ASPECT, color, soft=s * 0.02)
    # eye
    ellipse(x + f * s * 0.50, y - s * 0.04 * ASPECT, s * 0.045, s * 0.045 * ASPECT, [0.04, 0.04, 0.04])
    ellipse(x + f * s * 0.51, y - s * 0.05 * ASPECT, s * 0.015, s * 0.015 * ASPECT, [1, 1, 1])
    if tail:
        polygon([[x - f * s * 0.48, y], [x - f * s * 0.86, y - s * 0.22 * ASPECT], [x - f * s * 0.72, y],
                 [x - f * s * 0.86, y + s * 0.22 * ASPECT]], _shade(color, -0.1), soft=s * 0.02)
    if fins:
        polygon([[x - f * s * 0.05, y - s * 0.22 * ASPECT], [x + f * s * 0.12, y - s * 0.44 * ASPECT],
                 [x + f * s * 0.22, y - s * 0.20 * ASPECT]], _shade(color, -0.15), soft=s * 0.02)
        polygon([[x - f * s * 0.05, y + s * 0.22 * ASPECT], [x + f * s * 0.08, y + s * 0.40 * ASPECT],
                 [x + f * s * 0.18, y + s * 0.20 * ASPECT]], _shade(color, -0.1), soft=s * 0.02)

# --------------------------------------------------------------------------- vehicles
def boat(x, y, s=0.25, hull=None, sail=None, mast=True, sea_y=None):
    if hull is None:
        hull = [0.30, 0.18, 0.10]
    if sail is None:
        sail = [0.92, 0.88, 0.80]
    w = s
    hh = s * 0.28
    # hull
    polygon(smooth([[x - w * 0.62, y - hh], [x + w * 0.62, y - hh], [x + w * 0.42, y + hh * 0.5],
                    [x - w * 0.42, y + hh * 0.5]], 4), hull, soft=s * 0.02)
    line([[x - w * 0.58, y - hh * 0.72], [x + w * 0.58, y - hh * 0.72]], s * 0.022, _shade(hull, 0.25))
    if mast:
        line([[x - w * 0.05, y - hh], [x - w * 0.05, y - s * 1.35]], s * 0.022, _shade(hull, -0.2))
        polygon([[x - w * 0.04, y - s * 1.30], [x + w * 0.52, y - hh * 1.05], [x - w * 0.04, y - hh * 1.15]], sail, soft=s * 0.015)
        polygon([[x - w * 0.06, y - s * 1.22], [x - w * 0.46, y - hh * 1.05], [x - w * 0.06, y - hh * 1.15]], _shade(sail, -0.08), soft=s * 0.015)

def car(x, y, s=0.3, color=None, kind="sports", facing=1.0):
    if color is None:
        color = [0.65, 0.08, 0.08]
    f = float(facing)
    w = s
    h = s * (0.30 if kind == "sports" else 0.42 if kind == "truck" else 0.36)
    # shadow
    ellipse(x, y + h * 0.02, w * 0.56, h * 0.10 * ASPECT, [0.02, 0.02, 0.03], soft=w * 0.04, opacity=0.55)
    if kind == "truck":
        polygon([[x - w * 0.5, y - h * 0.25], [x + w * 0.5, y - h * 0.25], [x + w * 0.5, y - h], [x - w * 0.5, y - h]], color, soft=s * 0.02)
        rect(x + f * w * 0.22, y - h * 0.65, w * 0.3, h * 0.62, _shade(color, -0.15), radius=s * 0.02, soft=s * 0.015)
    else:
        # lower body
        polygon(smooth([[x - w * 0.5, y - h * 0.28], [x - w * 0.42, y - h * 0.52], [x + w * 0.42, y - h * 0.52],
                        [x + w * 0.5, y - h * 0.28]], 4), color, soft=s * 0.02)
        # cabin
        roof_h = h * (0.42 if kind == "sports" else 0.52)
        polygon(smooth([[x - w * 0.30, y - h * 0.50], [x - w * 0.16, y - h * 0.50 - roof_h],
                        [x + w * 0.16, y - h * 0.50 - roof_h], [x + w * 0.32, y - h * 0.50]], 4), color, soft=s * 0.02)
        # windows
        polygon([[x - w * 0.20, y - h * 0.52], [x - w * 0.12, y - h * 0.50 - roof_h * 0.82],
                 [x + w * 0.12, y - h * 0.50 - roof_h * 0.82], [x + w * 0.22, y - h * 0.52]], [0.18, 0.26, 0.34], soft=s * 0.015)
        line([[x, y - h * 0.52], [x, y - h * 0.50 - roof_h * 0.80]], s * 0.014, _shade(color, -0.3))
        # headlights
        ellipse(x + f * w * 0.42, y - h * 0.34, w * 0.05, h * 0.06 * ASPECT, [1.0, 0.95, 0.75], soft=s * 0.02)
    # wheels
    for sx in (-0.30, 0.30):
        ellipse(x + sx * w, y - h * 0.08, w * 0.115, w * 0.115 * ASPECT, [0.04, 0.04, 0.05], soft=s * 0.012)
        ellipse(x + sx * w, y - h * 0.08, w * 0.055, w * 0.055 * ASPECT, [0.55, 0.56, 0.60], soft=s * 0.008)
    # highlight
    line([[x - w * 0.30, y - h * 0.46], [x + w * 0.30, y - h * 0.46]], s * 0.014, _shade(color, 0.35), soft=s * 0.006, opacity=0.7)

def spaceship(x, y, s=0.3, color=None, engine=None, angle=-20.0, seed=1):
    if color is None:
        color = [0.62, 0.66, 0.72]
    if engine is None:
        engine = [0.35, 0.75, 1.0]
    g = rng(seed)
    # engine plume (behind)
    layer_begin(opacity=0.85, blur=s * 0.04, blend="add")
    ellipse(x - s * 0.75, y + s * 0.18, s * 0.40, s * 0.10 * ASPECT, engine, soft=s * 0.06)
    ellipse(x - s * 0.60, y + s * 0.18, s * 0.22, s * 0.06 * ASPECT, [1, 1, 1], soft=s * 0.04)
    layer_end()
    # hull
    polygon([[x - s * 0.62, y - s * 0.05], [x - s * 0.28, y - s * 0.26], [x + s * 0.35, y - s * 0.20],
             [x + s * 0.78, y + s * 0.02], [x + s * 0.30, y + s * 0.22], [x - s * 0.30, y + s * 0.20]],
            color, soft=s * 0.02)
    # canopy
    ellipse(x + s * 0.22, y - s * 0.06, s * 0.20, s * 0.10 * ASPECT, [0.15, 0.30, 0.42], soft=s * 0.02)
    ellipse(x + s * 0.18, y - s * 0.09, s * 0.08, s * 0.035 * ASPECT, [0.75, 0.9, 1.0], soft=s * 0.02, opacity=0.7)
    # wings / panels
    polygon([[x - s * 0.10, y + s * 0.16], [x + s * 0.20, y + s * 0.16], [x - s * 0.02, y + s * 0.46], [x - s * 0.34, y + s * 0.40]],
            _shade(color, -0.22), soft=s * 0.02)
    polygon([[x - s * 0.05, y - s * 0.22], [x + s * 0.18, y - s * 0.20], [x + s * 0.04, y - s * 0.44], [x - s * 0.2, y - s * 0.4]],
            _shade(color, 0.1), soft=s * 0.02)
    # panel lines
    line([[x - s * 0.5, y + s * 0.02], [x + s * 0.4, y - s * 0.02]], s * 0.012, _shade(color, -0.35), opacity=0.7)
    # engine nozzle
    rect(x - s * 0.70, y + s * 0.18, s * 0.14, s * 0.18, _shade(color, -0.4), radius=s * 0.03)
    # lights
    for k in range(5):
        ellipse(x + s * (0.42 + 0.07 * k), y + s * 0.10, s * 0.016, s * 0.016 * ASPECT, [1.0, 0.85, 0.55])

# --------------------------------------------------------------------------- nature & misc
def flower(x, y, s=0.06, petal=None, center=None, petals=6, stem=True):
    if petal is None:
        petal = [0.90, 0.35, 0.45]
    if center is None:
        center = [1.0, 0.82, 0.25]
    if stem:
        line([[x, y + s * 1.6], [x + s * 0.12, y + s * 0.4], [x, y]], s * 0.10, [0.18, 0.36, 0.16])
        ellipse(x + s * 0.35, y + s * 0.9, s * 0.32, s * 0.14 * ASPECT, [0.20, 0.40, 0.18], angle=-25.0, soft=s * 0.04)
    for k in range(int(petals)):
        a = 2.0 * math.pi * k / petals + 0.3
        px = x + math.cos(a) * s * 0.55
        py = y + math.sin(a) * s * 0.55 * ASPECT
        ellipse(px, py, s * 0.42, s * 0.26 * ASPECT, _shade(petal, (k % 2) * 0.08), angle=a * 180.0 / math.pi, soft=s * 0.06)
    ellipse(x, y, s * 0.30, s * 0.30 * ASPECT, center, soft=s * 0.05)

def planet(x, y, r=0.12, color=None, band_color=None, ring=True, seed=1):
    if color is None:
        color = [0.65, 0.42, 0.30]
    if band_color is None:
        band_color = _shade(color, 0.22)
    g = rng(seed)
    ellipse(x, y, r, r * ASPECT, color, soft=r * 0.05)
    for k in range(5):
        yy = y + (g() - 0.5) * r * 1.4 * ASPECT
        ellipse(x, yy, r * (0.7 + 0.25 * g()), r * 0.07 * ASPECT, band_color, soft=r * 0.06, opacity=0.45)
    ellipse(x - r * 0.3, y - r * 0.3 * ASPECT, r * 0.45, r * 0.35 * ASPECT, _shade(color, 0.25), soft=r * 0.18, opacity=0.4)
    if ring:
        line(arc(x, y, r * 1.7, r * 0.42 * ASPECT, 0.0, 360.0, 40), r * 0.10, _shade(color, 0.3), closed=True, opacity=0.55)

def fire(x, y, w=0.10, h=0.22, seed=1):
    g = rng(seed)
    layer_begin(opacity=0.9, blur=w * 0.18, blend="add")
    ellipse(x, y - h * 0.35, w * 0.75, h * 0.42 * ASPECT, [1.0, 0.35, 0.08], soft=w * 0.2)
    ellipse(x, y - h * 0.45, w * 0.48, h * 0.32 * ASPECT, [1.0, 0.62, 0.15], soft=w * 0.15)
    ellipse(x, y - h * 0.52, w * 0.24, h * 0.20 * ASPECT, [1.0, 0.92, 0.55], soft=w * 0.1)
    for k in range(4):
        ox = (g() - 0.5) * w * 0.8
        polygon([[x + ox - w * 0.12, y - h * 0.3], [x + ox + (g() - 0.5) * w * 0.2, y - h * (0.8 + g() * 0.4)],
                 [x + ox + w * 0.12, y - h * 0.3]], [1.0, 0.45 + 0.3 * g(), 0.1], soft=w * 0.08)
    layer_end()

def smoke(x, y, w=0.10, h=0.30, seed=1, color=None, opacity=0.30, count=7):
    if color is None:
        color = [0.55, 0.55, 0.58]
    g = rng(seed)
    layer_begin(opacity=opacity, blur=w * 0.25, blend="normal")
    for k in range(int(count)):
        t = k / max(1, count - 1)
        cx = x + (g() - 0.5) * w * (0.5 + t) + t * w * 0.5
        cy = y - h * t
        rr = w * (0.35 + 0.6 * t)
        ellipse(cx, cy, rr, rr * ASPECT, _shade(color, (g() - 0.5) * 0.2), soft=rr * 0.35, opacity=0.8)
    layer_end()

def reflection(x, y, w=0.2, h=0.3, color=None, seed=1, strength=0.35):
    """Soft vertical reflection smear below (x, y)."""
    if color is None:
        color = [0.6, 0.7, 0.85]
    g = rng(seed)
    layer_begin(opacity=strength, blur=w * 0.12, blend="screen")
    for k in range(7):
        t = k / 6.0
        yy = y + h * t
        ww = w * (1.0 - 0.5 * t) * (0.7 + 0.3 * g())
        line([[x - ww, yy], [x + ww, yy]], h * 0.05 * (1.0 - 0.4 * t), _shade(color, -0.2 * t))
    layer_end()
'''
