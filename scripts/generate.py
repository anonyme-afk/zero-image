"""Generate an image from a natural-language prompt with the ZERO-IMAGE engine."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zero_image.api import ZeroImageAPI


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--quality", default="balanced", choices=["draft", "fast", "balanced", "high", "ultra"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--format", default="png", dest="output_format")
    ap.add_argument("--style", default=None)
    ap.add_argument("--ddim-steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=1.5)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--models", default="experiments/ae")
    args = ap.parse_args()
    api = ZeroImageAPI(output_dir=args.out, experiment_dir=args.models)
    params = {"prompt": args.prompt, "width": args.width, "height": args.height, "quality": args.quality,
              "seed": args.seed, "output_format": args.output_format, "ddim_steps": args.ddim_steps,
              "guidance": args.guidance}
    if args.style:
        params["style"] = args.style
    res = api.generate_image(params, wait=True, timeout=1800)
    if res["status"] == "succeeded":
        a = res["result"]["asset"]
        print(json.dumps({"status": "succeeded", "asset_id": a["id"], "path": a["path"], "uri": a["uri"],
                          "metrics": a["metadata"].get("metrics", {})}, indent=1))
    else:
        print(json.dumps({"status": res["status"], "error": res.get("error")}, indent=1))
        sys.exit(1)


if __name__ == "__main__":
    main()
