"""Train the text encoder + latent diffusion transformer from scratch."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zero_image.training.dataset import ImageTextDataset
from zero_image.training.tokenizer import SimpleTokenizer
from zero_image.training.trainers import train_diffusion

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/coco")
    ap.add_argument("--out", default="experiments/ae")
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    ds = ImageTextDataset(args.data)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tok_path = out / "tokenizer.json"
    if tok_path.exists():
        tok = SimpleTokenizer.load(tok_path)
    else:
        tok = SimpleTokenizer.build([c for caps in ds.captions for c in caps])
        tok.save(tok_path)
    summary = train_diffusion(ds, tok, args.out, steps=args.steps, batch=args.batch, lr=args.lr, seed=args.seed,
                              resume=args.resume, progress_callback=lambda r: print(json.dumps(r), flush=True))
    print("SUMMARY", json.dumps(summary), flush=True)

if __name__ == "__main__":
    main()
