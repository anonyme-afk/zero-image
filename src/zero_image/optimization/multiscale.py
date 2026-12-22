"""Coarse-to-fine schedules and random-crop selection (generalised from the reference method)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Stage:
    name: str
    width: int
    height: int
    crop: int | None  # square crop side in pixels at this stage's render scale, None = whole image
    until: float  # cumulative fraction of total steps at which this stage ends


def _fit(w: int, h: int, max_w: int, max_h: int) -> tuple[int, int]:
    scale = min(max_w / w, max_h / h, 1.0)
    return max(16, int(round(w * scale))), max(16, int(round(h * scale)))


def make_schedule(total_steps: int, target_width: int, target_height: int, *, quick: bool = False) -> list[Stage]:
    """Build a resolution/crop schedule for optimising toward a target of the given size.

    Whole-frame stages learn global composition; full-resolution stages use random crops
    (as in the reference method) because full-frame rendering at high resolution is
    prohibitive on CPU.
    """
    w, h = int(target_width), int(target_height)
    longest = max(w, h)
    shortest = min(w, h)
    stages: list[Stage] = []

    def add(name: str, rw: int, rh: int, crop: int | None, until: float) -> None:
        stages.append(Stage(name, int(rw), int(rh), None if crop is None else int(crop), float(until)))

    if longest <= 128:
        add("coarse", *_fit(w, h, 64, 64), None, 0.35)
        add("full", w, h, None, 1.0)
        return stages

    c1w, c1h = _fit(w, h, 128 if not quick else 96, 128 if not quick else 96)
    add("coarse", c1w, c1h, None, 0.10)

    if longest <= 256:
        crop3 = max(80, int(round(shortest * 0.58)))
        add("crops-coarse", w, h, crop3, 0.55)
        crop4 = max(64, int(round(shortest * 0.44)))
        add("crops-fine", w, h, crop4, 1.0)
        return stages

    c2w, c2h = _fit(w, h, 256 if not quick else 192, 256 if not quick else 192)
    add("shape", c2w, c2h, None, 0.20)
    crop3 = max(96, int(round(shortest * 0.45)))
    add("crops-coarse", w, h, crop3, 0.50)
    crop4 = max(80, int(round(shortest * 0.30)))
    add("crops-fine", w, h, crop4, 1.0)
    return stages


def stage_at(schedule: list[Stage], step: int, total_steps: int) -> Stage:
    f = (step - 1) / max(1, total_steps)
    for st in schedule:
        if f < st.until:
            return st
    return schedule[-1]


def pick_crop(rng: np.random.Generator, width: int, height: int, crop: int | None,
              error_map: np.ndarray | None = None, error_bias: float = 0.55) -> tuple[int, int, int, int] | None:
    """Choose a crop window (x0,y0,w,h) in pixels.  Whole image when crop is None."""
    if crop is None:
        return None
    cw = int(min(crop, width))
    ch = int(min(crop, height))
    if cw >= width and ch >= height:
        return None
    if error_map is not None and rng.random() < error_bias:
        em = np.asarray(error_map, dtype=np.float64)
        if em.ndim == 2 and em.size > 0:
            em = np.clip(em, 0, None) ** 1.2 + 1e-9
            p = em.ravel() / em.sum()
            idx = int(rng.choice(p.size, p=p))
            ey, ex = divmod(idx, em.shape[1])
            cx = ex / em.shape[1] * width
            cy = ey / em.shape[0] * height
            x0 = int(np.clip(cx - cw / 2 + rng.uniform(-0.1, 0.1) * cw, 0, width - cw))
            y0 = int(np.clip(cy - ch / 2 + rng.uniform(-0.1, 0.1) * ch, 0, height - ch))
            return x0, y0, cw, ch
    x0 = int(rng.integers(0, max(1, width - cw + 1)))
    y0 = int(rng.integers(0, max(1, height - ch + 1)))
    return x0, y0, cw, ch
