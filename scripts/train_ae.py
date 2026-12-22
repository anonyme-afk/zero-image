"""Train the Gaussian-splat autoencoder from scratch (COCO val2017 subset, 64x64)."""
import argparse, json, sys, threading
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zero_image.training.dataset import ImageTextDataset
from zero_image.training.trainers import train_autoencoder

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/coco")
    ap.add_argument("--out", default="experiments/ae")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    ds = ImageTextDataset(args.data)
    ds.manifest().save(Path(args.out) / "dataset_manifest.json") if Path(args.out).mkdir(parents=True, exist_ok=True) is None else None
    summary = train_autoencoder(ds, args.out, steps=args.steps, batch=args.batch, lr=args.lr, seed=args.seed,
                                resume=args.resume, progress_callback=lambda r: print(json.dumps(r), flush=True))
    print("SUMMARY", json.dumps(summary), flush=True)

if __name__ == "__main__":
    main()
