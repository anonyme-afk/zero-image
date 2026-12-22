"""Dataset ingestion with provenance manifest (COCO val2017 subset, 64x64)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass
class DatasetManifest:
    name: str
    source_url: str
    split: str
    license: str
    notes: str
    n_images: int
    n_captions: int
    image_size: int
    sha256_arrays: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "DatasetManifest":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return DatasetManifest(**{k: d[k] for k in DatasetManifest.__dataclass_fields__ if k in d})


class ImageTextDataset:
    """In-memory 64x64 image array + captions with deterministic train/val split."""

    def __init__(self, root: str | Path = "datasets/coco", val_fraction: float = 0.05, seed: int = 0):
        self.root = Path(root)
        arr = np.load(self.root / "coco_val2017_64.npy")
        meta = json.loads((self.root / "coco_val2017_captions.json").read_text(encoding="utf-8"))
        self.images = torch.from_numpy(arr)  # (N,64,64,3) uint8
        self.ids: list[int] = meta["ids"]
        self.captions: list[list[str]] = meta["captions"]
        n = len(self.ids)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        n_val = int(n * val_fraction)
        self.val_idx = np.sort(perm[:n_val])
        self.train_idx = np.sort(perm[n_val:])
        self.n = n

    def manifest(self) -> DatasetManifest:
        h = hashlib.sha256()
        h.update(self.images.numpy().tobytes()[: 1 << 20])
        return DatasetManifest(
            name="COCO 2017 val subset (64x64)",
            source_url="http://images.cocodataset.org/zips/val2017.zip + annotations_trainval2017.zip",
            split="val2017",
            license="Captions: CC BY 4.0. Images: Flickr photos under the CC licences recorded per image by COCO.",
            notes="Preprocessed to 64x64 RGB for small-scale from-scratch training. Not redistributed in the repo.",
            n_images=int(self.n),
            n_captions=int(sum(len(c) for c in self.captions)),
            image_size=64,
            sha256_arrays=h.hexdigest(),
        )

    def sample_batch(self, batch_size: int, rng: np.random.Generator, *, split: str = "train",
                     return_captions: bool = False):
        pool = self.train_idx if split == "train" else self.val_idx
        idx = rng.choice(pool, size=batch_size, replace=True)
        imgs = self.images[idx].float().permute(0, 3, 1, 2) / 255.0  # (B,3,64,64)
        if not return_captions:
            return imgs
        caps = [self.captions[i][int(rng.integers(0, len(self.captions[i])))] for i in idx]
        return imgs, caps
