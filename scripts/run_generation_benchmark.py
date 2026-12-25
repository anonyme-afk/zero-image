"""Honest benchmark of the 10 acceptance prompts through the v0.6 GenerationAPI.

This script exercises the *heuristic* fallback compiler (no LLM in the loop): it
shows the floor of the engine, not the ceiling reached when an LLM authors the
scene/program.  Metrics are measured, never invented.

Usage:  PYTHONPATH=src python scripts/run_generation_benchmark.py [--quality draft]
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

PROMPTS = [
    ("01_portrait", "photorealistic portrait of a woman, natural window light, detailed skin and eyes"),
    ("02_dog_forest", "a realistic dog standing in a green forest, photograph"),
    ("03_boat_sunset", "a fishing boat in a rough ocean at sunset, dramatic waves"),
    ("04_city_night", "a futuristic city at night with neon lights and reflections"),
    ("05_sports_car", "a photorealistic red sports car on a road at sunset"),
    ("06_interior", "an architectural interior of a grand library with tall shelves"),
    ("07_castle", "a fantasy castle on a mountain under a stormy sky"),
    ("08_anime", "an anime character portrait with colorful hair and big eyes"),
    ("09_spaceship", "a sci-fi spaceship flying near a planet"),
    ("10_underwater", "a tropical underwater scene with fish and coral reef"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/generation_benchmark")
    ap.add_argument("--quality", default="draft")
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    api = GenerationAPI(output_dir=out)
    results = []
    for name, prompt in PROMPTS:
        t0 = time.time()
        try:
            r = api.generate_image(prompt, width=args.width, height=args.height,
                                   quality=args.quality, seed=args.seed)
            d = r.get("diagnostics", {})
            results.append({
                "name": name, "prompt": prompt, "status": "ok", "seconds": round(time.time() - t0, 2),
                "path": r.get("path"), "quality_path": r.get("quality_path"),
                "shapes": d.get("shapes"), "materials": d.get("materials"), "lights": d.get("lights"),
                "mean_luminance": d.get("mean_luminance"), "std_luminance": d.get("std_luminance"),
                "edge_density": d.get("edge_density"), "mean_saturation": d.get("mean_saturation"),
                "colorfulness": d.get("colorfulness"), "render_seconds": d.get("render_seconds"),
            })
        except Exception as exc:  # noqa: BLE001
            results.append({"name": name, "prompt": prompt, "status": "error", "error": f"{type(exc).__name__}: {exc}"})
        print(json.dumps({k: results[-1].get(k) for k in ("name", "status", "seconds", "quality_path", "shapes", "mean_luminance", "edge_density")}), flush=True)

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
