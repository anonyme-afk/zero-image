"""Deterministic prompt → field-scene compiler (heuristic fallback, no learned model).

``generate_image(prompt)`` normally expects the connected LLM to author the visual program (that is
where semantic understanding lives).  When no program is supplied, this module builds a plausible
scene from simple keyword rules so the tool never fails or returns nothing — and is honest about
being a heuristic: it recognises a small vocabulary (sky/time of day, sun/moon/stars, mountains,
sea/water, forest/trees, city/buildings, snow/rain, portrait/person, dog/cat/bird, fire, desert,
flowers, castle, car/boat) and composes the corresponding field-2D shapes with lighting that
matches the requested mood.

It is deliberately NOT presented as a text encoder: the real semantic path is the LLM-authored
program (``production`` quality) — this is the deterministic fallback ("heuristic" quality).
"""

from __future__ import annotations

from typing import Any

PALETTES = {
    "day": {"top": [0.10, 0.28, 0.62], "mid": [0.42, 0.62, 0.86], "low": [0.82, 0.87, 0.92]},
    "sunset": {"top": [0.07, 0.09, 0.28], "mid": [0.48, 0.24, 0.36], "low": [0.97, 0.55, 0.26]},
    "night": {"top": [0.01, 0.02, 0.08], "mid": [0.03, 0.05, 0.16], "low": [0.10, 0.11, 0.22]},
    "dawn": {"top": [0.14, 0.18, 0.40], "mid": [0.72, 0.48, 0.46], "low": [1.0, 0.76, 0.52]},
    "storm": {"top": [0.10, 0.11, 0.14], "mid": [0.24, 0.26, 0.30], "low": [0.44, 0.44, 0.47]},
}

WORDS = {
    "sunset": ("time", "sunset"), "dusk": ("time", "sunset"), "coucher": ("time", "sunset"),
    "sunrise": ("time", "dawn"), "dawn": ("time", "dawn"),
    "night": ("time", "night"), "nuit": ("time", "night"), "midnight": ("time", "night"), "moon": ("moon", True),
    "stars": ("stars", True), "storm": ("time", "storm"), "orage": ("time", "storm"), "rain": ("rain", True),
    "pluie": ("rain", True), "snow": ("snow", True), "neige": ("snow", True),
    "mountain": ("mountains", True), "montagne": ("mountains", True), "alps": ("mountains", True),
    "sea": ("water", True), "ocean": ("water", True), "mer": ("water", True), "lake": ("water", True),
    "water": ("water", True), "river": ("water", True), "beach": ("water", True), "plage": ("water", True),
    "forest": ("forest", True), "forêt": ("forest", True), "foret": ("forest", True), "trees": ("forest", True),
    "arbre": ("forest", True), "jungle": ("forest", True), "woods": ("forest", True),
    "city": ("city", True), "ville": ("city", True), "skyline": ("city", True), "buildings": ("city", True),
    "castle": ("castle", True), "château": ("castle", True), "chateau": ("castle", True),
    "portrait": ("portrait", True), "woman": ("portrait", True), "man": ("portrait", True),
    "face": ("portrait", True), "visage": ("portrait", True), "person": ("portrait", True),
    "dog": ("dog", True), "chien": ("dog", True), "cat": ("cat", True), "chat": ("cat", True),
    "bird": ("bird", True), "oiseau": ("bird", True),
    "boat": ("boat", True), "bateau": ("boat", True), "ship": ("boat", True), "voilier": ("boat", True),
    "car": ("car", True), "voiture": ("car", True),
    "desert": ("desert", True), "désert": ("desert", True), "dune": ("desert", True),
    "flower": ("flowers", True), "fleurs": ("flowers", True), "fleur": ("flowers", True), "garden": ("flowers", True),
    "fire": ("fire", True), "feu": ("fire", True), "campfire": ("fire", True),
    "house": ("house", True), "maison": ("house", True), "cabin": ("house", True),
    "road": ("road", True), "route": ("road", True),
}


def parse_prompt(prompt: str) -> dict[str, Any]:
    low = (prompt or "").lower()
    feats: dict[str, Any] = {"time": "day"}
    found: list[str] = []
    for word, (key, val) in WORDS.items():
        if word in low:
            if key == "time":
                feats["time"] = val
            else:
                feats[key] = True
            found.append(key)
    feats["found"] = found
    return feats


def compile_prompt(prompt: str, *, width: int = 576, height: int = 384, seed: int = 0) -> dict[str, Any]:
    """Build a field-2D scene from prompt keywords (heuristic fallback path)."""
    f = parse_prompt(prompt)
    pal = PALETTES.get(f["time"], PALETTES["day"])
    night = f["time"] == "night"
    horizon = 0.62
    bg: dict[str, Any] = {"type": "asset_sky", "horizon": horizon, "top": pal["top"], "mid": pal["mid"],
                          "low": pal["low"], "clouds": 0.35 if f["time"] != "storm" else 0.7}
    if f.get("moon") or night:
        bg["sun"] = [0.72, 0.22]
        bg["sun_radius"] = 0.022
        bg["sun_color"] = [0.75, 0.82, 1.0]
    elif f["time"] == "sunset":
        bg["sun"] = [0.55, 0.58]
        bg["sun_radius"] = 0.055
        bg["sun_color"] = [1.0, 0.72, 0.42]
    elif f["time"] in ("dawn",):
        bg["sun"] = [0.5, 0.60]
        bg["sun_radius"] = 0.05
        bg["sun_color"] = [1.0, 0.80, 0.55]
    elif f["time"] != "storm":
        bg["sun"] = [0.78, 0.18]
        bg["sun_radius"] = 0.035
        bg["sun_color"] = [1.0, 0.95, 0.85]

    materials: dict[str, Any] = {
        "ground": {"albedo": [0.22, 0.20, 0.17] if not f.get("snow") else [0.82, 0.85, 0.90],
                   "roughness": 0.85, "height": 0.03, "bevel": 0.6, "noise": 0.18, "noise_scale": 12.0},
        "mountain_far": {"albedo": [0.20, 0.19, 0.28] if not night else [0.08, 0.09, 0.16],
                         "roughness": 0.9, "height": 0.03, "bevel": 0.8, "noise": 0.22, "noise_scale": 6.0},
        "water": {"albedo": [0.03, 0.08, 0.14] if not f["time"] == "sunset" else [0.20, 0.11, 0.10],
                  "roughness": 0.12, "metallic": 0.35, "height": 0.012, "bevel": 0.2, "noise": 0.10, "noise_scale": 40.0},
        "tree": {"albedo": [0.08, 0.22, 0.10], "roughness": 0.75, "height": 0.10, "bevel": 0.85, "noise": 0.30, "noise_scale": 26.0},
        "trunk": {"albedo": [0.20, 0.13, 0.08], "roughness": 0.8, "height": 0.06, "bevel": 0.7, "noise": 0.2, "noise_scale": 18.0},
        "building": {"albedo": [0.07, 0.08, 0.12], "roughness": 0.6, "height": 0.04, "bevel": 0.4, "noise": 0.12, "noise_scale": 8.0},
        "window": {"albedo": [1.0, 0.82, 0.42], "roughness": 0.3, "height": 0.01, "bevel": 0.3,
                   "emission": [1.0, 0.78, 0.36], "emission_strength": 2.2},
        "stone": {"albedo": [0.52, 0.51, 0.50], "roughness": 0.8, "height": 0.07, "bevel": 0.7, "noise": 0.25, "noise_scale": 14.0},
        "roof": {"albedo": [0.36, 0.14, 0.13], "roughness": 0.7, "height": 0.05, "bevel": 0.6, "noise": 0.2, "noise_scale": 12.0},
        "skin": {"albedo": [0.80, 0.60, 0.48], "roughness": 0.42, "height": 0.05, "bevel": 0.95, "noise": 0.04, "noise_scale": 14.0},
        "hair": {"albedo": [0.12, 0.08, 0.06], "roughness": 0.35, "height": 0.07, "bevel": 0.9, "noise": 0.30, "noise_scale": 30.0},
        "cloth": {"albedo": [0.14, 0.20, 0.32], "roughness": 0.8, "height": 0.05, "bevel": 0.9, "noise": 0.16, "noise_scale": 18.0},
        "fur": {"albedo": [0.42, 0.28, 0.16], "roughness": 0.6, "height": 0.08, "bevel": 0.95, "noise": 0.35, "noise_scale": 34.0},
        "hull": {"albedo": [0.30, 0.18, 0.10], "roughness": 0.6, "height": 0.06, "bevel": 0.8, "noise": 0.2, "noise_scale": 14.0},
        "sail": {"albedo": [0.92, 0.88, 0.80], "roughness": 0.7, "height": 0.04, "bevel": 0.8, "noise": 0.1, "noise_scale": 12.0},
        "sand": {"albedo": [0.74, 0.62, 0.42], "roughness": 0.9, "height": 0.02, "bevel": 0.5, "noise": 0.15, "noise_scale": 10.0},
        "flower": {"albedo": [0.85, 0.30, 0.42], "roughness": 0.6, "height": 0.06, "bevel": 0.95, "noise": 0.15, "noise_scale": 20.0},
        "flame": {"albedo": [1.0, 0.5, 0.1], "roughness": 0.5, "height": 0.02, "emission": [1.0, 0.55, 0.15],
                  "emission_strength": 4.0},
    }
    shapes: list[dict[str, Any]] = []
    z = 0.0

    def add(**kw):
        nonlocal z
        z += 0.01
        kw.setdefault("z", z)
        shapes.append(kw)

    # ground
    if f.get("water"):
        add(type="plane", cx=0.5, cy=(horizon + 1.0) / 2, w=2.0, h=(1.0 - horizon) * 1.05, material="water")
    elif f.get("desert"):
        add(type="plane", cx=0.5, cy=0.78, w=2.0, h=0.5, material="sand")
    else:
        add(type="plane", cx=0.5, cy=0.80, w=2.0, h=0.5, material="ground")
    # mountains
    if f.get("mountains"):
        import random
        rnd = random.Random(seed or 3)
        n = 5
        pts = [[0.0, 1.0]]
        for i in range(n + 1):
            x = i / n
            y = 0.0 if i in (0, n) else horizon - 0.16 * (0.45 + 0.55 * rnd.random())
            pts.append([x, y])
        pts.append([1.0, 1.0])
        add(type="polygon", points=pts, material="mountain_far", soft=0.002)
        # second ridge
        pts2 = [[0.0, 1.0]]
        for i in range(7):
            x = i / 6
            pts2.append([x, horizon - 0.05 * rnd.random() + 0.02])
        pts2.append([1.0, 1.0])
        add(type="polygon", points=pts2, material="ground", soft=0.002)
    # city skyline
    if f.get("city"):
        import random
        rnd = random.Random((seed or 1) + 11)
        x = 0.0
        for i in range(11):
            w = 0.07 + rnd.random() * 0.05
            h = 0.10 + rnd.random() * 0.22
            add(type="box", cx=x + w / 2, cy=horizon - h / 2 + 0.01, w=w, h=h, material="building", round=0.01)
            cols = 2
            rows = max(2, int(h / 0.035))
            for r_ in range(rows):
                for c_ in range(cols):
                    if rnd.random() < 0.45:
                        add(type="box", cx=x + w * (c_ + 0.5) / cols, cy=horizon - h + 0.02 + (r_ + 0.5) * (h / rows),
                            w=w / cols * 0.35, h=h / rows * 0.35, material="window")
            x += w + 0.012
        bg["clouds"] = 0.15
    # trees / forest
    if f.get("forest"):
        import random
        rnd = random.Random((seed or 2) + 7)
        n = 7
        for i in range(n):
            cx = (i + 0.5) / n + (rnd.random() - 0.5) * 0.05
            base = 0.66 + rnd.random() * 0.10
            th = 0.20 + rnd.random() * 0.14
            add(type="box", cx=cx, cy=base - th * 0.15, w=0.012, h=th * 0.35, material="trunk", round=0.05)
            for k in range(3):
                add(type="ellipse", cx=cx + (rnd.random() - 0.5) * 0.03, cy=base - th * (0.35 + 0.22 * k),
                    rx=0.048 - 0.008 * k, ry=0.060 - 0.010 * k, material="tree", soft=0.004)
    # castle / house
    if f.get("castle"):
        add(type="box", cx=0.5, cy=horizon - 0.05, w=0.18, h=0.14, material="stone", round=0.01)
        for k in range(3):
            tx = 0.36 + 0.14 * k
            add(type="box", cx=tx, cy=horizon - 0.14, w=0.04, h=0.20 + 0.04 * (k % 2), material="stone", round=0.02)
            add(type="polygon", points=[[tx - 0.028, horizon - 0.27], [tx, horizon - 0.33], [tx + 0.028, horizon - 0.27]],
                material="roof")
    if f.get("house"):
        add(type="box", cx=0.55, cy=horizon - 0.01, w=0.15, h=0.11, material="stone", round=0.01)
        add(type="polygon", points=[[0.44, horizon - 0.06], [0.55, horizon - 0.15], [0.66, horizon - 0.06]], material="roof")
    # portrait bust
    if f.get("portrait"):
        add(type="ellipse", cx=0.5, cy=0.86, rx=0.26, ry=0.42, material="cloth")
        add(type="ellipse", cx=0.5, cy=0.47, rx=0.15, ry=0.19, material="hair")
        add(type="ellipse", cx=0.5, cy=0.485, rx=0.115, ry=0.155, material="skin")
        add(type="ellipse", cx=0.46, cy=0.47, rx=0.022, ry=0.013, material="hair")
        add(type="ellipse", cx=0.54, cy=0.47, rx=0.022, ry=0.013, material="hair")
        add(type="ellipse", cx=0.5, cy=0.545, rx=0.032, ry=0.011, material="roof")
    # animals
    if f.get("dog") or f.get("cat"):
        cx, cy = 0.5, 0.78
        add(type="ellipse", cx=cx, cy=cy, rx=0.14, ry=0.075, material="fur")
        add(type="ellipse", cx=cx + 0.14, cy=cy - 0.075, rx=0.055, ry=0.055, material="fur")
        add(type="ellipse", cx=cx + 0.175, cy=cy - 0.055, rx=0.032, ry=0.022, material="fur")
        for sx in (-0.08, 0.08):
            add(type="box", cx=cx + sx, cy=cy + 0.075, w=0.022, h=0.10, material="fur", round=0.4)
        add(type="capsule", points=[[cx - 0.13, cy - 0.01], [cx - 0.20, cy - 0.09]], width=0.022, material="fur")
    if f.get("bird"):
        add(type="ellipse", cx=0.6, cy=0.3, rx=0.05, ry=0.022, material="building")
        add(type="polygon", points=[[0.56, 0.30], [0.50, 0.27], [0.56, 0.32]], material="building")
        add(type="polygon", points=[[0.64, 0.30], [0.70, 0.27], [0.64, 0.32]], material="building")
    # boat
    if f.get("boat"):
        wy = horizon + 0.14
        add(type="polygon", points=[[0.30, wy - 0.02], [0.46, wy - 0.02], [0.43, wy + 0.035], [0.33, wy + 0.035]],
            material="hull")
        add(type="polygon", points=[[0.38, wy - 0.03], [0.38, wy - 0.20], [0.50, wy - 0.05]], material="sail")
    # flowers
    if f.get("flowers"):
        import random
        rnd = random.Random((seed or 5) + 3)
        for i in range(9):
            cx = 0.08 + 0.84 * (i + rnd.random() * 0.6) / 9
            cy = 0.86 + rnd.random() * 0.08
            add(type="ellipse", cx=cx, cy=cy, rx=0.022, ry=0.022, material="flower", soft=0.003)
    # fire
    if f.get("fire"):
        for k in range(3):
            add(type="ellipse", cx=0.5 + (k - 1) * 0.01, cy=0.80 - 0.03 * k, rx=0.05 - 0.012 * k, ry=0.075 - 0.02 * k,
                material="flame", soft=0.01)
        add(type="point_placeholder", cx=0.5, cy=0.75) if False else None
    # car / road
    if f.get("road"):
        add(type="polygon", points=[[0.42, 1.0], [0.58, 1.0], [0.53, horizon], [0.47, horizon]], material="building")
    if f.get("car"):
        cy = 0.80
        add(type="box", cx=0.5, cy=cy, w=0.24, h=0.07, material="roof", round=0.35)
        add(type="box", cx=0.5, cy=cy - 0.055, w=0.13, h=0.05, material="roof", round=0.4)
        for sx in (-0.075, 0.075):
            add(type="ellipse", cx=0.5 + sx, cy=cy + 0.04, rx=0.035, ry=0.035, material="building")

    # weather overlays as soft noise shapes
    if f.get("rain"):
        add(type="noise", scale=70.0, octaves=3, amount=0.22, seed=4.0, contrast=1.6)
    if f.get("snow"):
        add(type="noise", scale=45.0, octaves=3, amount=0.16, seed=9.0, contrast=1.4)

    # lights by time of day
    lights: list[dict[str, Any]] = []
    if night:
        lights.append({"type": "directional", "direction": [0.35, -0.55, -0.75], "color": [0.62, 0.72, 1.0], "intensity": 1.6})
        lights.append({"type": "ambient", "color": [0.25, 0.30, 0.50], "intensity": 0.5})
    elif f["time"] == "sunset":
        lights.append({"type": "directional", "direction": [0.55, -0.35, -0.75], "color": [1.0, 0.66, 0.38], "intensity": 3.6})
        lights.append({"type": "ambient", "color": [0.45, 0.40, 0.55], "intensity": 0.35})
    elif f["time"] == "dawn":
        lights.append({"type": "directional", "direction": [-0.5, -0.4, -0.75], "color": [1.0, 0.82, 0.68], "intensity": 2.8})
    elif f["time"] == "storm":
        lights.append({"type": "directional", "direction": [-0.3, -0.6, -0.7], "color": [0.75, 0.80, 0.90], "intensity": 1.4})
        lights.append({"type": "ambient", "color": [0.35, 0.38, 0.45], "intensity": 0.6})
    else:
        lights.append({"type": "directional", "direction": [-0.45, -0.6, -0.7], "color": [1.0, 0.95, 0.86], "intensity": 3.2})
        lights.append({"type": "ambient", "color": [0.45, 0.52, 0.65], "intensity": 0.35})

    post = {"exposure": 1.0 if not night else 1.15, "contrast": 1.05, "saturation": 1.08, "temperature": 0.0,
            "bloom": 0.22, "bloom_threshold": 0.72, "vignette": 0.28, "grain": 0.012, "dof": 0.25, "fog": 0.06,
            "fog_color": pal["low"]}
    if f["time"] == "sunset":
        post["temperature"] = 0.15
    elif night:
        post["temperature"] = -0.2
    return {"name": prompt[:100], "width": int(width), "height": int(height), "background": bg,
            "materials": materials, "shapes": shapes, "lights": lights, "post": post,
            "render": {"aa": 1, "soft_shadows": True, "shadow_steps": 16},
            "_compiler": {"path": "heuristic", "features": sorted(set(f["found"]))}}
