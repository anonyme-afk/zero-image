"""Differentiable 2D Gaussian-splat rasteriser (clean-room implementation, PyTorch).

Mathematical model
------------------
Each primitive i carries nine parameters:

    pos_i = (x_i, y_i)            normalised position in [0,1]^2
    log_scale_i = (ls_x, ls_y)    log standard deviations, in units of the render width W
    rot_i                         rotation angle
    colour_logit_i = (r,g,b)      logits; colour = sigmoid(logit)
    opacity_logit_i               logit; strength a_i = max_opacity * sigmoid(opacity_logit)

For a pixel centre p = (px+0.5, py+0.5) and centre c_i = (x_i W, y_i H) the anisotropic
Gaussian weight is

    w_i(p) = a_i * exp(-0.5 * q_i(p)),
    q_i(p) = A_i dx^2 + 2 B_i dx dy + C_i dy^2,   (dx,dy) = p - c_i

with the precision matrix built from the rotated scales (c=cos rot, s=sin rot):

    ix = 1/sx^2, iy = 1/sy^2
    A = c^2 ix + s^2 iy,  B = c s (ix - iy),  C = s^2 ix + c^2 iy

All primitives are accumulated into (colour_sum, weight_sum) maps, then composited:

    cov = 1 - exp(-sum_w)
    out = bg * (1 - cov) + (sum(w*rgb) / (sum_w + eps)) * cov

The accumulation is order independent (normalised splatting), differentiable, and evaluated
with a local-patch scatter: every splat is evaluated only on a P×P pixel window around its
centre, bucketed by its screen-space size, and scattered with ``index_add``.  This makes the
cost O(sum_i P_i^2) instead of O(N·H·W), and lets gradients flow to every parameter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

# (upper bound of max(sx, sy) in pixels, patch size P)
SCALE_BUCKETS: tuple[tuple[float, int], ...] = (
    (1.2, 7), (1.8, 11), (2.6, 16), (3.6, 22), (5.0, 30), (7.0, 42), (9.5, 57), (13.0, 78),
    (18.0, 108), (25.0, 150), (36.0, 216), (float("inf"), 288),
)

# memory budget (number of scalar elements per chunk) for the scatter buffers
CHUNK_ELEMENTS = 2_000_000


@dataclass
class RasterStats:
    n_splats: int
    points_evaluated: int
    width: int
    height: int


def _sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x)


def render_gaussians(
    pos: torch.Tensor,
    log_scale: torch.Tensor,
    rot: torch.Tensor,
    color_logit: torch.Tensor,
    opacity_logit: torch.Tensor,
    width: int,
    height: int,
    *,
    background: tuple[float, float, float] | torch.Tensor = (0.5, 0.5, 0.5),
    max_opacity: float = 3.0,
    window: tuple[int, int, int, int] | None = None,
    chunk_elements: int = CHUNK_ELEMENTS,
    return_stats: bool = False,
):
    """Render N Gaussian primitives to an RGB image (H,W,3) in [0,1].

    Parameters
    ----------
    pos : (N,2) normalised centre positions (x/W, y/H).
    log_scale : (N,2) log standard deviations (units of W).
    rot : (N,) rotation radians.
    color_logit : (N,3) colour logits.
    opacity_logit : (N,) opacity logits.
    width, height : output size in pixels.
    window : optional (x0, y0, w, h) pixel crop; returns the crop only.  Coordinates are
        still interpreted in the full ``width``×``height`` frame.
    """
    n = pos.shape[0]
    device = pos.device
    dtype = pos.dtype
    if window is None:
        x0, y0, w, h = 0, 0, int(width), int(height)
    else:
        x0, y0, w, h = (int(v) for v in window)
        if w <= 0 or h <= 0:
            raise ValueError("empty render window")

    if isinstance(background, torch.Tensor):
        bg = background.to(device=device, dtype=dtype).reshape(1, 1, 3)
    else:
        bg = torch.tensor(background, device=device, dtype=dtype).reshape(1, 1, 3)

    if n == 0:
        out = bg.expand(h, w, 3).clone()
        if return_stats:
            return out, RasterStats(0, 0, w, h)
        return out

    cx = pos[:, 0] * width - x0
    cy = pos[:, 1] * height - y0
    scale = torch.exp(log_scale) * width
    sx, sy = scale[:, 0], scale[:, 1]
    c, s = torch.cos(rot), torch.sin(rot)
    ix, iy = 1.0 / (sx * sx + 1e-12), 1.0 / (sy * sy + 1e-12)
    A = c * c * ix + s * s * iy
    B = c * s * (ix - iy)
    C = s * s * ix + c * c * iy
    amp = max_opacity * torch.sigmoid(opacity_logit)
    rgb = torch.sigmoid(color_logit)

    smax = torch.maximum(sx, sy).detach()
    acc = torch.zeros(h * w, 4, device=device, dtype=dtype)
    lo = 0.0
    points = 0
    for hi, patch in SCALE_BUCKETS:
        sel = torch.nonzero((smax > lo) & (smax <= hi), as_tuple=False).squeeze(1)
        lo = hi
        if sel.numel() == 0:
            continue
        offs = torch.arange(patch, device=device) - patch // 2
        oy, ox = torch.meshgrid(offs, offs, indexing="ij")
        ox = ox.reshape(1, -1).to(dtype)
        oy = oy.reshape(1, -1).to(dtype)
        chunk = max(1, int(chunk_elements // (patch * patch)))
        for k in range(0, sel.numel(), chunk):
            idx = sel[k : k + chunk]
            bx = torch.floor(cx[idx]).detach().long().unsqueeze(1)
            by = torch.floor(cy[idx]).detach().long().unsqueeze(1)
            px = bx + ox.long()
            py = by + oy.long()
            dx = px.to(dtype) + 0.5 - cx[idx].unsqueeze(1)
            dy = py.to(dtype) + 0.5 - cy[idx].unsqueeze(1)
            q = A[idx].unsqueeze(1) * dx * dx + 2.0 * B[idx].unsqueeze(1) * dx * dy + C[idx].unsqueeze(1) * dy * dy
            inside = ((px >= 0) & (px < w) & (py >= 0) & (py < h)).to(dtype)
            wgt = amp[idx].unsqueeze(1) * torch.exp(-0.5 * q) * inside
            flat_idx = (py.clamp(0, h - 1) * w + px.clamp(0, w - 1)).reshape(-1)
            contrib = torch.cat([wgt.unsqueeze(2) * rgb[idx].unsqueeze(1), wgt.unsqueeze(2)], dim=2).reshape(-1, 4)
            acc = acc.index_add(0, flat_idx, contrib)
            points += int(px.numel())

    ws = acc[:, 3:4]
    cov = 1.0 - torch.exp(-ws)
    out = (bg.reshape(1, 3) * (1.0 - cov) + acc[:, :3] / (ws + 1e-5) * cov).reshape(h, w, 3)
    if return_stats:
        return out, RasterStats(int(n), points, w, h)
    return out


class GaussianRasterizer:
    """Convenience wrapper bound to an output size and background colour."""

    def __init__(self, width: int, height: int, background: tuple[float, float, float] = (0.5, 0.5, 0.5),
                 max_opacity: float = 3.0):
        self.width, self.height = int(width), int(height)
        self.background = background
        self.max_opacity = float(max_opacity)

    def render(self, model, *, window=None, return_stats: bool = False):
        return render_gaussians(
            model.pos, model.log_scale, model.rot, model.color_logit, model.opacity_logit,
            self.width, self.height, background=self.background, max_opacity=self.max_opacity,
            window=window, return_stats=return_stats,
        )


def select_visible(
    pos: torch.Tensor,
    log_scale: torch.Tensor,
    width: int,
    height: int,
    window: tuple[int, int, int, int] | None = None,
    *,
    sigma_k: float = 3.0,
) -> torch.Tensor:
    """Indices of primitives whose sigma_k·σ bounding box intersects the render window."""
    n = pos.shape[0]
    if window is None or n == 0:
        return torch.arange(n, device=pos.device)
    x0, y0, w, h = window
    with torch.no_grad():
        cx = pos[:, 0] * width
        cy = pos[:, 1] * height
        r = sigma_k * torch.exp(log_scale).max(dim=1).values * width
        m = (cx > x0 - r) & (cx < x0 + w + r) & (cy > y0 - r) & (cy < y0 + h + r)
    return torch.nonzero(m, as_tuple=False).squeeze(1)
