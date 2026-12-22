"""Splat refinement stage: turns a coarse generated image into a high-resolution raster
image through the differentiable Gaussian rasteriser and gradient-based optimisation.

There is NO reference photograph here.  The coarse image produced by the generative model
is the *starting point*: splats are initialised from its pixels, then optimised against
multi-scale targets derived from that same image (bicubic upsampling, progressively
sharpened detail targets) with L1 + SSIM + gradient objectives, error-driven densification
and random-crop optimisation.  This is optimisation-based super-resolution / painterly
rendering, not semantic invention: it sharpens and textures what the generator produced.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from zero_image.engine.errors import JobCancelledError
from zero_image.engine.gaussian_model import GaussianModel
from zero_image.engine.rasterizer import render_gaussians, select_visible
from zero_image.generation.reconstruction import resize_target, to_rgb_tensor
from zero_image.optimization.adam_optimizer import SparseAdam
from zero_image.optimization.densification import densify_from_error, n_target_for_step
from zero_image.optimization.losses import gradient_loss, high_frequency_loss, l1_loss, reconstruction_loss, ssim
from zero_image.optimization.multiscale import make_schedule, pick_crop, stage_at


@dataclass
class RefinementConfig:
    width: int = 512
    height: int = 512
    steps: int = 80
    n_initial: int = 800
    n_max: int = 3000
    seed: int = 0
    device: str = "cpu"
    sharpness: float = 1.0
    w_grad: float = 0.12
    w_hf: float = 0.06
    background: tuple[float, float, float] = (0.5, 0.5, 0.5)
    log_every: int = 20
    max_seconds: float | None = None
    cancel_event: threading.Event | None = None
    progress_callback: Callable[[dict[str, Any]], None] | None = None


@dataclass
class RefinementResult:
    image: Image.Image
    tensor: torch.Tensor
    metrics: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)


def _blur(t: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian blur of (H,W,3) tensor via separable conv (small kernel)."""
    k = int(max(3, round(sigma * 6))) | 1
    x = torch.arange(k, dtype=t.dtype) - k // 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kh = g.view(1, 1, 1, k).repeat(3, 1, 1, 1)
    kv = g.view(1, 1, k, 1).repeat(3, 1, 1, 1)
    t4 = t.permute(2, 0, 1).unsqueeze(0)
    t4 = F.conv2d(t4, kh, padding=(0, k // 2), groups=3)
    t4 = F.conv2d(t4, kv, padding=(k // 2, 0), groups=3)
    return t4.squeeze(0).permute(1, 2, 0)


def detail_target(base: torch.Tensor, strength: float) -> torch.Tensor:
    """Sharpen an upsampled image into a 'detail' target (unsharp mask + local contrast)."""
    if strength <= 0:
        return base
    sig = max(0.8, min(base.shape[0], base.shape[1]) / 110.0)
    blur = _blur(base, sig)
    hp = base - blur
    out = base + strength * 1.1 * hp
    # local contrast (S-curve around local mean)
    out = out + strength * 0.12 * (base - blur) * (1.0 - (base - 0.5).abs() * 1.5)
    return out.clamp(0, 1)


def refine_image(
    coarse: Image.Image | np.ndarray | torch.Tensor,
    config: RefinementConfig | None = None,
    *,
    output_path: str | Path | None = None,
) -> RefinementResult:
    cfg = config or RefinementConfig()
    t_start = time.time()
    device = torch.device(cfg.device)
    coarse_t = to_rgb_tensor(coarse).to(device)
    ch, cw = coarse_t.shape[0], coarse_t.shape[1]
    W, H = int(cfg.width), int(cfg.height)

    cache: dict[tuple[int, int, str], torch.Tensor] = {}

    def get_target(w: int, h: int, stage_name: str) -> torch.Tensor:
        level = "detail" if stage_name in ("crops-coarse", "crops-fine", "detail") else "base"
        if stage_name == "crops-fine":
            level = "fine"
        key = (int(w), int(h), level)
        if key not in cache:
            base = resize_target(coarse_t, int(w), int(h))
            if level == "base":
                cache[key] = base
            elif level == "detail":
                cache[key] = detail_target(base, cfg.sharpness * 0.8)
            else:
                cache[key] = detail_target(base, cfg.sharpness * 1.25)
        return cache[key]

    capacity = int(max(cfg.n_max, cfg.n_initial) + 64)
    model = GaussianModel(capacity=capacity, device=device)
    model.init_from_image(coarse_t, cfg.n_initial, seed=cfg.seed, amp_logit=-1.0, scale_px=1.6)
    opt = SparseAdam(model.params(), lrs=[0.003, 0.02, 0.02, 0.025, 0.025])
    schedule = make_schedule(cfg.steps, W, H, quick=False)
    rng = np.random.default_rng(cfg.seed + 101)
    bg = tuple(float(v) for v in cfg.background)
    history: list[dict[str, Any]] = []
    err_map: np.ndarray | None = None

    def emit(status: str, **kw: Any) -> None:
        if cfg.progress_callback is not None:
            try:
                cfg.progress_callback({"status": status, "total_steps": cfg.steps, **kw})
            except Exception:  # noqa: BLE001
                pass

    for step in range(1, cfg.steps + 1):
        if cfg.cancel_event is not None and cfg.cancel_event.is_set():
            raise JobCancelledError("refinement cancelled")
        if cfg.max_seconds is not None and time.time() - t_start > cfg.max_seconds:
            break
        stage = stage_at(schedule, step, cfg.steps)
        sw, sh = stage.width, stage.height
        window = pick_crop(rng, sw, sh, stage.crop, error_map=err_map if stage.crop else None)
        pos, log_scale, rot, color_logit, opacity_logit = model.active()
        idx = select_visible(pos, log_scale, sw, sh, window)
        if idx.numel() == 0:
            idx = torch.arange(model.n, device=device)
        opt.zero_grad()
        out = render_gaussians(pos[idx], log_scale[idx], rot[idx], color_logit[idx], opacity_logit[idx],
                               sw, sh, background=bg, max_opacity=model.amp_max, window=window)
        x0, y0, w, h = (0, 0, sw, sh) if window is None else window
        tg = get_target(sw, sh, stage.name)[y0:y0 + h, x0:x0 + w]
        if sw >= 160 and min(w, h) >= 24:
            loss, parts = reconstruction_loss(out, tg, w_l1=0.8, w_ssim=0.2,
                                              w_grad=cfg.w_grad if stage.crop is not None else 0.0,
                                              w_hf=cfg.w_hf if stage.name == "crops-fine" else 0.0)
        else:
            loss = l1_loss(out, tg)
            parts = {"l1": float(loss.detach())}
        loss.backward()
        f = step / max(1, cfg.steps)
        decay = 1.0 if f < 0.5 else 0.2 ** ((f - 0.5) / 0.5)
        opt.step(idx=idx, decay=decay, lr_mults=[160.0 / sw, 1.0, 1.0, 1.0, 1.0])
        model.clamp_()

        if step >= 20:
            interval = 20 if stage.crop is None else 8
            if step % interval == 0:
                tgt_n = min(capacity, n_target_for_step(step, cfg.steps, cfg.n_initial, cfg.n_max))
                k = tgt_n - model.n
                if k > 0:
                    with torch.no_grad():
                        em = (out.detach() - tg).abs().mean(dim=-1)
                        densify_from_error(model, k, em, window, sw, sh, out.detach(), rng, seed=step)
        if stage.crop is not None and step % 30 == 0:
            with torch.no_grad():
                lw, lh = 64, max(32, int(round(64 * sh / sw / 8)) * 8)
                low = model.render(lw, lh, background=bg)
                err_map = (low - get_target(lw, lh, "base")).abs().mean(dim=-1).cpu().numpy()
        history.append({"step": step, "stage": stage.name, "n_splats": model.n, "loss": float(loss.detach()), **parts})
        if step % cfg.log_every == 0 or step == cfg.steps:
            emit("running", step=step, loss=float(loss.detach()), n_splats=model.n, stage=stage.name,
                 elapsed=round(time.time() - t_start, 1))

    with torch.no_grad():
        final = model.render(W, H, background=bg).clamp(0, 1)
    base_ref = resize_target(coarse_t, W, H)
    metrics = {
        "width": W, "height": H, "steps": cfg.steps, "n_splats": model.n,
        "psnr_vs_upscaled_coarse": round(-10.0 * math.log10(max(((final - base_ref) ** 2).mean().item(), 1e-12)), 2),
        "ssim_vs_upscaled_coarse": round(float(ssim(final, base_ref)), 4),
        "elapsed_seconds": round(time.time() - t_start, 2),
    }
    img = Image.fromarray((final.cpu().numpy() * 255 + 0.5).astype(np.uint8), mode="RGB")
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        img.save(output_path)
    emit("completed", step=cfg.steps, metrics=metrics)
    return RefinementResult(image=img, tensor=final.cpu(), metrics=metrics, history=history)
