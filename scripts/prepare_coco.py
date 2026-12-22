"""Download COCO val2017 images + captions and preprocess them to 64x64 for small-scale training.

Dataset provenance: captions are CC BY 4.0; images are Flickr photos under the CC licences
recorded per image by COCO.  Neither images nor the derived arrays are redistributed in the
repository — this script fetches them locally.
"""
import argparse, json, os, sys, urllib.request, zipfile
from pathlib import Path
import numpy as np
from PIL import Image

URLS = {
    "val2017.zip": "http://images.cocodataset.org/zips/val2017.zip",
    "annotations.zip": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
}


def download(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    print("downloading", url, "->", dst, flush=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets/coco")
    ap.add_argument("--size", type=int, default=64)
    args = ap.parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        download(url, root / name)
    with zipfile.ZipFile(root / "annotations.zip") as z:
        member = next(n for n in z.namelist() if n.endswith("captions_val2017.json"))
        z.extract(member, root)
        ann_path = root / member
    img_dir = root / "val2017"
    if not img_dir.exists():
        with zipfile.ZipFile(root / "val2017.zip") as z:
            z.extractall(root)
        # normalise layout: root/val2017/<id>.jpg
        nested = root / "val2017" / "val2017"
        if nested.exists():
            for f in nested.iterdir():
                f.replace(root / "val2017" / f.name)
            nested.rmdir()
    ann = json.loads(ann_path.read_text(encoding="utf-8"))
    caps: dict[int, list[str]] = {}
    for a in ann["annotations"]:
        caps.setdefault(a["image_id"], []).append(a["caption"])
    ids = sorted(caps)
    arr = np.zeros((len(ids), args.size, args.size, 3), dtype=np.uint8)
    for i, img_id in enumerate(ids):
        p = root / "val2017" / f"{img_id:012d}.jpg"
        arr[i] = np.asarray(Image.open(p).convert("RGB").resize((args.size, args.size), Image.LANCZOS))
    np.save(root / "coco_val2017_64.npy", arr)
    (root / "coco_val2017_captions.json").write_text(json.dumps({"ids": ids, "captions": [caps[i] for i in ids]}), encoding="utf-8")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from zero_image.training.dataset import ImageTextDataset
    ImageTextDataset(root).manifest().save(root / "dataset_manifest.json")
    print("done:", arr.shape)


if __name__ == "__main__":
    main()
