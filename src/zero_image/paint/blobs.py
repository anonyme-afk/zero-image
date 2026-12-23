"""Gradient-descent blob painter — turns an LLM-defined target into tens of thousands of Gaussians.

The method is the one demonstrated by ``sirioberati/gradient-descent-for-a-face`` (clean-room
re-implementation, no code copied): start from random soft colour blobs, render them with the
differentiable Gaussian rasteriser, measure how wrong the picture is against the target, and
nudge every blob's 9 numbers (position, log-scale, rotation, colour, opacity) with Adam.
Blur-first-then-sharp coarse-to-fine stages, random crops and error-driven densification are
provided by :mod:`zero_image.generation.reconstruction`.

Here the target is NOT a photo: it is the raster produced from the LLM's own instructions
(2D canvas program — see :mod:`zero_image.paint.canvas`).  No image goes in; a blob painting
comes out.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw

from zero_image.generation.reconstruction import ReconstructionConfig, reconstruct_image


@dataclass
class BlobPaintConfig:
    steps: int = 240
    n_initial: int = 300
    n_max: int = 3000
    seed: int = 7
    max_seconds: float | None = None
    snapshot_steps: list[int] | None = None
    snapshot_max_side: int = 192
    quick: bool = False
    device: str = "cpu"
    ssim_from_width: int = 160
    background: tuple[float, float, float] = (0.5, 0.5, 0.5)


@dataclass
class BlobPaintResult:
    image: Image.Image
    metrics: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    snapshots: list[dict[str, Any]] = field(default_factory=list)


def default_snapshot_steps(steps: int) -> list[int]:
    """Steps worth previewing: noise (0), early, mid and end of training."""
    fracs = [0.0, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0]
    out = sorted({int(round(f * steps)) for f in fracs} | {1})
    return [s for s in out if 0 <= s <= steps]


def paint_target(
    target: Image.Image | np.ndarray,
    config: BlobPaintConfig | None = None,
    *,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> BlobPaintResult:
    """Learn ``target`` with Gaussian blobs from noise (gradient descent)."""
    cfg = config or BlobPaintConfig()
    rcfg = ReconstructionConfig(
        steps=int(cfg.steps), n_initial=int(cfg.n_initial), n_max=int(cfg.n_max), seed=int(cfg.seed),
        device=cfg.device, quick=bool(cfg.quick), ssim_from_width=int(cfg.ssim_from_width),
        background=tuple(float(v) for v in cfg.background), max_seconds=cfg.max_seconds,
        progress_callback=progress_callback, snapshot_steps=cfg.snapshot_steps,
        snapshot_max_side=int(cfg.snapshot_max_side),
    )
    res = reconstruct_image(target, rcfg)
    metrics = dict(res.metrics)
    metrics["mode"] = "blob_painting"
    metrics["blob_count"] = int(res.metrics.get("n_splats", 0))
    if res.history:
        losses = [h.get("loss", 0.0) for h in res.history]
        metrics["loss_first"] = round(float(losses[0]), 5)
        metrics["loss_last"] = round(float(losses[-1]), 5)
    return BlobPaintResult(image=res.image, metrics=metrics, history=res.history, snapshots=res.snapshots)


def filmstrip(snapshots: list[dict[str, Any]], *, cols: int | None = None, pad: int = 8,
              label_h: int = 18) -> Image.Image | None:
    """Compose preview snapshots into a labelled grid (steps 0 → end)."""
    snaps = [s for s in snapshots if s.get("image") is not None]
    if not snaps:
        return None
    n = len(snaps)
    cols = cols or min(n, 4)
    rows = int(math.ceil(n / cols))
    sw, sh = snaps[0]["width"], snaps[0]["height"]
    cell_w, cell_h = sw + pad, sh + pad + label_h
    sheet = Image.new("RGB", (cols * cell_w + pad, rows * cell_h + pad), (16, 16, 20))
    d = ImageDraw.Draw(sheet)
    for i, s in enumerate(snaps):
        r, c = divmod(i, cols)
        x = pad + c * cell_w
        y = pad + r * cell_h
        im = Image.fromarray(s["image"], mode="RGB")
        if im.size != (sw, sh):
            im = im.resize((sw, sh), Image.LANCZOS)
        sheet.paste(im, (x, y))
        d.text((x + 2, y + sh + 3), f"step {s['step']}  -  {s['n_splats']} blobs", fill=(225, 225, 225))
    return sheet


def save_filmstrip(snapshots: list[dict[str, Any]], path: str | Path, **kw: Any) -> Path | None:
    sheet = filmstrip(snapshots, **kw)
    if sheet is None:
        return None
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(p)
    return p


def compare_sheet(target: Image.Image, painted: Image.Image, path: str | Path | None = None) -> Image.Image:
    """Side-by-side target (LLM instructions) vs blob painting."""
    w, h = target.size
    sheet = Image.new("RGB", (w * 2 + 12, h + 24), (16, 16, 20))
    sheet.paste(target.convert("RGB"), (0, 24))
    sheet.paste(painted.convert("RGB"), (w + 12, 24))
    d = ImageDraw.Draw(sheet)
    d.text((4, 5), "target from LLM instructions (canvas)", fill=(225, 225, 225))
    d.text((w + 16, 5), "blob painting (gradient descent, from noise)", fill=(225, 225, 225))
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        sheet.save(path)
    return sheet
