"""10 acceptance prompts with LLM-authored field scenes (the intended path).

Each prompt is paired with a scene program written against the building blocks of
``zero_image.visual.field_library`` (exposed to scene programs as ``fl``) — except
the portrait, which uses the procedural anatomy system (`portrait=`).
Run:  PYTHONPATH=src python scripts/run_generation_benchmark_llm.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image, ImageDraw  # noqa: E402

from zero_image.api.generation_api import GenerationAPI  # noqa: E402

CASES = [
    ("01_portrait", "photorealistic portrait of a woman, natural window light, detailed skin and eyes",
     None, {"gender": "female", "hairstyle": "long", "skin": "light", "hair": "brown", "eyes": "hazel",
            "lighting": "studio", "yaw": -0.12}),
    ("02_dog_forest", "a realistic dog standing in a green forest, photograph", '''
scene = fl.compose("dog in forest", W, H, bg=fl.sky_day(),
    parts=[fl.forest(base=0.62, count=18), fl.dog_bust(cx=0.5, cy=0.55, size=1.05)],
    lights=fl.light_day(), post=fl.camera_post())
''', None),
    ("03_boat_sunset", "a fishing boat in a rough ocean at sunset, dramatic waves", '''
scene = fl.compose("boat at sunset", W, H, bg=fl.sky_sunset(),
    parts=[fl.mountains(base=0.58, amp=0.16, layers=2), fl.sea(horizon=0.58, sunset=True),
           fl.boat(cx=0.46, cy=0.66, scale=1.5)],
    lights=fl.light_sunset(), post=fl.camera_post(exposure=1.05))
''', None),
    ("04_city_night", "a futuristic city at night with neon lights and reflections", '''
scene = fl.compose("neon city", W, H, bg=fl.sky_night(),
    parts=[fl.city_night(horizon=0.68, count=14)],
    lights=fl.light_night() + [{"type": "point", "position": [0.5, 0.62], "height": 0.3, "radius": 0.5,
                                 "color": [0.4, 0.8, 1.0], "intensity": 1.4}],
    post=fl.camera_post(exposure=1.15, bloom=0.35))
''', None),
    ("05_sports_car", "a photorealistic red sports car on a road at sunset", '''
scene = fl.compose("red sports car", W, H, bg=fl.sky_sunset(),
    parts=[fl.mountains(base=0.55, amp=0.14, layers=2), fl.sports_car(cx=0.5, cy=0.70, scale=1.15)],
    lights=fl.light_sunset() + [{"type": "directional", "direction": [0.2, -0.6, -0.75],
                                  "color": [0.75, 0.85, 1.0], "intensity": 0.9}],
    post=fl.camera_post())
''', None),
    ("06_interior", "an architectural interior of a grand library with tall shelves", '''
scene = fl.compose("grand library", W, H, bg={"type": "solid", "color": [0.10, 0.08, 0.07]},
    parts=[fl.library_interior()],
    lights=[{"type": "ambient", "color": [0.75, 0.62, 0.48], "intensity": 0.75},
            {"type": "point", "position": [0.5, 0.34], "height": 0.25, "radius": 0.55,
             "color": [1.0, 0.82, 0.55], "intensity": 2.6},
            {"type": "directional", "direction": [-0.4, -0.5, -0.75], "color": [1.0, 0.85, 0.65], "intensity": 1.6}],
    post=fl.camera_post(exposure=1.45))
''', None),
    ("07_castle", "a fantasy castle on a mountain under a stormy sky", '''
scene = fl.compose("storm castle", W, H, bg=fl.sky_storm(),
    parts=[fl.mountains(base=0.70, amp=0.30, layers=3), fl.castle(cx=0.5, base=0.70, scale=1.05)],
    lights=fl.light_storm(), post=fl.camera_post())
''', None),
    ("08_anime", "an anime character portrait with colorful hair and big eyes", '''
scene = fl.compose("anime portrait", W, H,
    bg={"type": "radial", "colors": [[0.98, 0.86, 0.92], [0.72, 0.60, 0.90], [0.40, 0.34, 0.62]],
        "center": [0.5, 0.42], "radii": [0.45, 0.45]},
    parts=[fl.anime_bust(cx=0.5, cy=0.44, size=1.15, hair=[0.32, 0.20, 0.78])],
    lights=[{"type": "directional", "direction": [-0.4, -0.45, -0.8], "color": [1.0, 0.96, 0.94], "intensity": 2.2},
            {"type": "ambient", "color": [0.72, 0.68, 0.85], "intensity": 0.85}],
    post=fl.camera_post(micro_contrast=0.3))
''', None),
    ("09_spaceship", "a sci-fi spaceship flying near a planet", '''
scene = fl.compose("spaceship", W, H,
    bg={"type": "linear", "colors": [[0.01, 0.01, 0.03], [0.04, 0.05, 0.12], [0.10, 0.08, 0.18]],
        "p0": [0.5, 0.0], "p1": [0.5, 1.0]},
    parts=[fl.spaceship(cx=0.44, cy=0.46, scale=1.15)],
    lights=[{"type": "directional", "direction": [-0.5, -0.4, -0.75], "color": [0.9, 0.94, 1.0], "intensity": 2.4},
            {"type": "ambient", "color": [0.28, 0.32, 0.5], "intensity": 0.7},
            {"type": "point", "position": [0.80, 0.80], "height": 0.4, "radius": 0.6,
             "color": [0.5, 0.65, 1.0], "intensity": 1.2}],
    post=fl.camera_post(bloom=0.4))
''', None),
    ("10_underwater", "a tropical underwater scene with fish and coral reef", '''
scene = fl.compose("tropical reef", W, H, bg=fl.sky_underwater(),
    parts=[fl.underwater_reef()],
    lights=[{"type": "directional", "direction": [0.1, -0.85, -0.5], "color": [0.55, 0.85, 0.95], "intensity": 2.0},
            {"type": "ambient", "color": [0.25, 0.55, 0.65], "intensity": 0.9},
            {"type": "point", "position": [0.5, 0.1], "height": 0.4, "radius": 0.6,
             "color": [0.6, 0.9, 1.0], "intensity": 1.2}],
    post=fl.camera_post(saturation=1.12, bloom=0.25))
''', None),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/generation_benchmark_llm")
    ap.add_argument("--quality", default="draft")
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    api = GenerationAPI(output_dir=out)
    results = []
    for name, prompt, prog, portrait in CASES:
        t0 = time.time()
        try:
            kw = {}
            if prog is not None:
                kw["program"] = f"W = {args.width}\nH = {args.height}\n" + prog
            if portrait is not None:
                kw["portrait"] = portrait
            r = api.generate_image(prompt, width=args.width, height=args.height, quality=args.quality,
                                   seed=args.seed, **kw)
            d = r.get("diagnostics", {})
            results.append({
                "name": name, "prompt": prompt, "status": "ok", "seconds": round(time.time() - t0, 2),
                "path": r.get("path"), "quality_path": r.get("quality_path"), "shapes": d.get("shapes"),
                "materials": d.get("materials"), "mean_luminance": d.get("mean_luminance"),
                "std_luminance": d.get("std_luminance"), "edge_density": d.get("edge_density"),
                "mean_saturation": d.get("mean_saturation"), "render_seconds": d.get("render_seconds"),
            })
        except Exception as exc:  # noqa: BLE001
            results.append({"name": name, "prompt": prompt, "status": "error", "error": f"{type(exc).__name__}: {exc}"})
        print(json.dumps({k: results[-1].get(k) for k in ("name", "status", "seconds", "quality_path", "shapes",
                                                          "mean_luminance", "edge_density", "error")}), flush=True)

    (out / "report.json").write_text(json.dumps(results, indent=1), encoding="utf-8")

    cell = 288
    pad = 20
    sheet = Image.new("RGB", (5 * cell, 2 * (cell + pad)), (18, 18, 20))
    draw = ImageDraw.Draw(sheet)
    for i, r in enumerate(results):
        cx, cy = (i % 5) * cell, (i // 5) * (cell + pad)
        draw.text((cx + 4, cy + 4), f"{r['name']}: {r['prompt'][:34]}", fill=(230, 230, 230))
        if r.get("path") and Path(r["path"]).exists():
            im = Image.open(r["path"]).convert("RGB").resize((cell, cell), Image.LANCZOS)
            sheet.paste(im, (cx, cy + pad))
    sheet_path = out / "contact_sheet.png"
    sheet.save(sheet_path)
    print("sheet:", sheet_path)


if __name__ == "__main__":
    main()
