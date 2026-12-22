"""Error-driven densification: allocate new primitives where the reconstruction is worst."""

from __future__ import annotations

import math

import numpy as np
import torch

from zero_image.engine.gaussian_model import GaussianModel


def n_target_for_step(step: int, total_steps: int, n_initial: int, n_max: int) -> int:
    """Piecewise-linear target count (same shape as the reference method)."""
    s_a, s_b, s_c = int(total_steps * 0.07), int(total_steps * 0.17), int(total_steps * 0.36)
    pts = [
        (0, n_initial),
        (s_a, int(min(n_max, n_initial * 2.3))),
        (s_b, int(min(n_max, n_initial * 6.0))),
        (s_c, int(n_max * 0.30)),
        (int(total_steps * 0.86), n_max),
        (total_steps, n_max),
    ]
    if step <= 0:
        return n_initial
    for (s0, n0), (s1, n1) in zip(pts, pts[1:]):
        if step <= s1:
            if s1 == s0:
                return int(n1)
            return int(n0 + (n1 - n0) * (step - s0) / (s1 - s0))
    return n_max


@torch.no_grad()
def densify_from_error(
    model: GaussianModel,
    k: int,
    error_map: torch.Tensor,
    window: tuple[int, int, int, int] | None,
    width: int,
    height: int,
    current_rgb: torch.Tensor,
    rng: np.random.Generator,
    *,
    scale_px: float = 1.2,
    amp_logit: float = -1.4,
    seed: int = 0,
) -> int:
    """Insert ``k`` primitives sampled from the reconstruction error of the current view.

    error_map : (h,w) absolute error of the rendered window (detached).
    current_rgb : (h,w,3) current rendered window, used to initialise colours.
    """
    if k <= 0:
        return 0
    h, w = error_map.shape
    if window is None:
        x0, y0 = 0, 0
    else:
        x0, y0 = window[0], window[1]
    err = error_map.detach().reshape(-1).cpu().double()
    err = err.clamp_min(0) ** 1.5 + 1e-6
    probs = (err / err.sum()).numpy()
    probs = probs / probs.sum()
    ind = rng.choice(probs.size, size=k, p=probs)
    g = torch.Generator(device="cpu").manual_seed(int(seed) + int(rng.integers(0, 1_000_000)))
    ind_t = torch.from_numpy(ind).long()
    ys = (ind_t // w).float() + torch.rand(k, generator=g)
    xs = (ind_t % w).float() + torch.rand(k, generator=g)
    pos = torch.stack([(x0 + xs) / width, (y0 + ys) / height], dim=1)
    cols = current_rgb.reshape(-1, 3).detach().cpu()[ind_t].clamp(0.02, 0.98)
    color_logit = torch.logit(cols)
    log_scale = math.log(scale_px / width) + torch.randn(k, 2, generator=g) * 0.15
    rot = torch.rand(k, generator=g) * math.pi
    opacity = torch.full((k,), float(amp_logit))
    return model.add_blobs(pos, color_logit, log_scale, rot, opacity)


@torch.no_grad()
def split_large_primitives(model: GaussianModel, count: int, rng: np.random.Generator, seed: int = 0) -> int:
    """Split the largest primitives into two smaller children (detail allocation)."""
    n = model.n
    if n == 0 or count <= 0:
        return 0
    scale = model.log_scale[:n].max(dim=1).values.detach().cpu().numpy()
    order = np.argsort(-scale)[:count]
    g = torch.Generator(device="cpu").manual_seed(int(seed) + int(rng.integers(0, 1_000_000)))
    pos = model.pos[:n].detach().cpu()[order].clone()
    log_scale = model.log_scale[:n].detach().cpu()[order].clone() - math.log(1.6)
    rot = model.rot[:n].detach().cpu()[order].clone()
    col = model.color_logit[:n].detach().cpu()[order].clone()
    amp = model.opacity_logit[:n].detach().cpu()[order].clone() - 0.3
    offs = (torch.rand(len(order), 2, generator=g) - 0.5) * torch.exp(log_scale) * 1.2
    pos = pos + offs
    return model.add_blobs(pos, col, log_scale, rot, amp)
