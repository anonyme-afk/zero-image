"""Generate the 10 required test prompts with the trained engine and build a comparison sheet."""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from PIL import Image, ImageDraw
from zero_image.api import ZeroImageAPI

PROMPTS = [
    ("01_portrait", "A photorealistic human portrait of a woman with natural light, detailed skin and eyes"),
    ("02_dog", "A realistic dog standing in a green natural environment, photograph"),
    ("03_mountain", "A cinematic mountain landscape at sunset with a lake and dramatic clouds"),
    ("04_castle", "A detailed medieval castle on a hill under a stormy sky"),
    ("05_city", "A realistic futuristic city at night with neon lights and reflections"),
    ("06_watch", "A product photograph of a metallic wristwatch on a dark surface"),
    ("07_spaceship", "A detailed science-fiction spaceship flying near a planet"),
    ("08_forest_rain", "A realistic forest during rainfall, mist and wet leaves"),
    ("09_anime", "An anime character portrait with colorful hair and big eyes"),
    ("10_interior", "A complex interior architectural scene, a grand library with tall shelves"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/required_prompts")
    ap.add_argument("--models", default="experiments/ae")
    ap.add_argument("--quality", default="balanced")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sheet", default="assets/examples/required_prompts_sheet.png")
    args = ap.parse_args()
    api = ZeroImageAPI(output_dir=args.out, experiment_dir=args.models)
    results = []
    for name, prompt in PROMPTS:
        t = time.time()
        res = api.generate_image({"prompt": prompt, "width": args.width, "height": args.height,
                                  "quality": args.quality, "seed": args.seed}, wait=True, timeout=1800)
        ok = res["status"] == "succeeded"
        rec = {"name": name, "prompt": prompt, "status": res["status"],
               "asset": res.get("result", {}).get("asset") if ok else None, "error": res.get("error")}
        results.append(rec)
        print(json.dumps({"name": name, "status": res["status"], "seconds": round(time.time() - t, 1),
                          "path": rec["asset"]["path"] if ok else None, "error": rec["error"]}), flush=True)
    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "required_prompts_report.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    # comparison sheet (2 rows x 5 cols) with prompt labels
    cell = 256; pad = 22
    sheet = Image.new("RGB", (5 * cell, 2 * (cell + pad)), (18, 18, 20))
    draw = ImageDraw.Draw(sheet)
    for i, r in enumerate(results):
        cx, cy = (i % 5) * cell, (i // 5) * (cell + pad)
        draw.text((cx + 4, cy + 4), r["name"] + ": " + r["prompt"][:34], fill=(230, 230, 230))
        if r["asset"]:
            im = Image.open(r["asset"]["path"]).convert("RGB").resize((cell, cell), Image.LANCZOS)
            sheet.paste(im, (cx, cy + pad))
    Path(args.sheet).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.sheet)
    print("sheet:", args.sheet)


if __name__ == "__main__":
    main()
