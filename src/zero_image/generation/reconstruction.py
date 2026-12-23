"""Mode A — reference-guided reconstruction.

Starts from random Gaussian primitives and progressively reconstructs a target image with
gradient descent: sparse Adam, coarse-to-fine resolution schedule, random-crop optimisation,
error-driven densification, SSIM+L1 objective, checkpoints and resume.

This validates the differentiable rasteriser and the optimisation methodology; it is not
the text-to-image generator (see ``generation/text_to_image.py``).
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from zero_image.engine.errors import JobCancelledError
from zero_image.engine.gaussian_model import GaussianModel
from zero_image.engine.rasterizer import render_gaussians, select_visible
from zero_image.optimization.adam_optimizer import SparseAdam
from zero_image.optimization.densification import densify_from_error, n_target_for_step
from zero_image.optimization.losses import l1_loss, psnr, reconstruction_loss, ssim
from zero_image.optimization.multiscale import make_schedule, pick_crop, stage_at


@dataclass
class ReconstructionConfig:
    steps: int = 1200
    n_initial: int = 1200
    n_max: int = 12000
    seed: int = 7
    device: str = "cpu"
    quick: bool = False
    ssim_from_width: int = 160
    w_l1: float = 0.8
    w_ssim: float = 0.2
    densify: bool = True
    background: tuple[float, float, float] = (0.5, 0.5, 0.5)
    log_every: int = 50
    checkpoint_dir: str | None = None
    checkpoint_every: int = 200
    resume: bool = False
    max_seconds: float | None = None
    cancel_event: threading.Event | None = None
    progress_callback: Callable[[dict[str, Any]], None] | None = None
    snapshot_steps: list[int] | None = None
    snapshot_max_side: int = 192


@dataclass
class ReconstructionResult:
    image: Image.Image
    tensor: torch.Tensor
    metrics: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    model_state: dict[str, Any] | None = None
    elapsed_seconds: float = 0.0
    snapshots: list[dict[str, Any]] = field(default_factory=list)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.image.save(p)
        return p


def to_rgb_tensor(target: Image.Image | np.ndarray | torch.Tensor) -> torch.Tensor:
    """Normalise any image input to a float32 tensor (H,W,3) in [0,1] on CPU."""
    if isinstance(target, torch.Tensor):
        t = target.detach().float().cpu()
        if t.ndim == 4:
            t = t[0]
        if t.shape[0] in (1, 3) and t.shape[-1] not in (1, 3):
            t = t.permute(1, 2, 0)
        if t.max() > 1.5:
            t = t / 255.0
        if t.shape[-1] == 1:
            t = t.repeat(1, 1, 3)
        return t.clamp(0, 1).contiguous()
    if isinstance(target, Image.Image):
        arr = np.asarray(target.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).contiguous()
    arr = np.asarray(target)
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    arr = arr.astype(np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    return torch.from_numpy(np.ascontiguousarray(arr)).clamp(0, 1)


def resize_target(target: torch.Tensor, w: int, h: int) -> torch.Tensor:
    if target.shape[1] == w and target.shape[0] == h:
        return target
    t = target.permute(2, 0, 1).unsqueeze(0)
    r = F.interpolate(t, size=(h, w), mode="bicubic", align_corners=False, antialias=True)
    return r.squeeze(0).permute(1, 2, 0).clamp(0, 1).contiguous()


def reconstruct_image(
    target: Image.Image | np.ndarray | torch.Tensor,
    config: ReconstructionConfig | None = None,
    *,
    output_path: str | Path | None = None,
) -> ReconstructionResult:
    cfg = config or ReconstructionConfig()
    t_start = time.time()
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    device = torch.device(cfg.device)

    target_full = to_rgb_tensor(target).to(device)
    th, tw = target_full.shape[0], target_full.shape[1]
    cache: dict[tuple[int, int], torch.Tensor] = {(tw, th): target_full}

    def get_target(w: int, h: int) -> torch.Tensor:
        key = (int(w), int(h))
        if key not in cache:
            cache[key] = resize_target(target_full, w, h)
        return cache[key]

    capacity = int(max(cfg.n_max, cfg.n_initial) + 64)
    model = GaussianModel(capacity=capacity, device=device)
    opt = SparseAdam(model.params(), lrs=[0.004, 0.02, 0.02, 0.03, 0.03])
    schedule = make_schedule(cfg.steps, tw, th, quick=cfg.quick)
    rng = np.random.default_rng(cfg.seed)
    bg = tuple(float(v) for v in cfg.background)

    ckpt_path = None
    if cfg.checkpoint_dir:
        ckpt_path = Path(cfg.checkpoint_dir) / "reconstruction_checkpoint.pt"
    start_step = 1
    history: list[dict[str, Any]] = []
    schedule_sig = f"{tw}x{th}|steps={cfg.steps}|n0={cfg.n_initial}|nmax={cfg.n_max}|quick={cfg.quick}"

    if cfg.resume and ckpt_path is not None and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if state.get("schedule_sig") == schedule_sig:
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            rng.bit_generator.state = state["rng"]
            start_step = int(state["step"]) + 1
            history = list(state.get("history", []))
        # else: incompatible checkpoint → start fresh

    if start_step == 1:
        model.init_random(cfg.n_initial, seed=cfg.seed)
    model.clamp_()

    err_map_np: np.ndarray | None = None
    stopped_early = False
    snapshots: list[dict[str, Any]] = []
    snap_set = set(int(v) for v in (cfg.snapshot_steps or []) if 0 <= int(v) <= cfg.steps)

    def take_snapshot(step_no: int) -> None:
        """Low-resolution preview of the current blob field (for filmstrips / progress)."""
        sw = min(int(cfg.snapshot_max_side), tw)
        sh = max(16, int(round(sw * th / max(1, tw))))
        with torch.no_grad():
            snap = model.render(sw, sh, background=bg).clamp(0, 1).cpu().numpy()
        snapshots.append({"step": int(step_no), "n_splats": int(model.n), "width": sw, "height": sh,
                          "image": (snap * 255.0 + 0.5).astype(np.uint8)})

    if 0 in snap_set:
        take_snapshot(0)

    def emit(status: str, **kw: Any) -> None:
        if cfg.progress_callback is not None:
            payload = {"status": status, "step": kw.pop("step", None), "total_steps": cfg.steps, **kw}
            try:
                cfg.progress_callback(payload)
            except Exception:  # noqa: BLE001 — progress callbacks must never break generation
                pass

    for step in range(start_step, cfg.steps + 1):
        if cfg.cancel_event is not None and cfg.cancel_event.is_set():
            if ckpt_path is not None:
                torch.save({
                    "step": step - 1, "model": model.state_dict(), "optimizer": opt.state_dict(),
                    "rng": rng.bit_generator.state, "history": history[-500:], "schedule_sig": schedule_sig,
                }, ckpt_path)
            raise JobCancelledError("reconstruction cancelled")
        if cfg.max_seconds is not None and (time.time() - t_start) > cfg.max_seconds:
            stopped_early = True
            break

        stage = stage_at(schedule, step, cfg.steps)
        W, H = stage.width, stage.height
        window = pick_crop(rng, W, H, stage.crop, error_map=err_map_np if stage.crop else None)
        n = model.n
        pos, log_scale, rot, color_logit, opacity_logit = model.active()
        idx = select_visible(pos, log_scale, W, H, window)
        if idx.numel() == 0:
            idx = torch.arange(n, device=device)

        opt.zero_grad()
        out = render_gaussians(
            pos[idx], log_scale[idx], rot[idx], color_logit[idx], opacity_logit[idx],
            W, H, background=bg, max_opacity=model.amp_max, window=window,
        )
        if window is None:
            x0, y0, w, h = 0, 0, W, H
        else:
            x0, y0, w, h = window
        tg = get_target(W, H)[y0:y0 + h, x0:x0 + w]

        if W >= cfg.ssim_from_width and min(w, h) >= 24:
            loss, parts = reconstruction_loss(out, tg, w_l1=cfg.w_l1, w_ssim=cfg.w_ssim)
        else:
            loss = l1_loss(out, tg)
            parts = {"l1": float(loss.detach())}
        loss.backward()

        f = step / max(1, cfg.steps)
        decay = 1.0 if f < 0.5 else 0.2 ** ((f - 0.5) / 0.5)
        lr_mults = [160.0 / W, 1.0, 1.0, 1.0, 1.0]
        opt.step(idx=idx, decay=decay, lr_mults=lr_mults)
        model.clamp_()

        # ---- error-driven densification --------------------------------------
        if cfg.densify and step >= 80:
            interval = 40 if stage.crop is None else 10
            if step % interval == 0:
                tgt_n = min(capacity, n_target_for_step(step, cfg.steps, cfg.n_initial, cfg.n_max))
                k = tgt_n - model.n
                if k > 0:
                    with torch.no_grad():
                        em = (out.detach() - tg).abs().mean(dim=-1)
                        densify_from_error(model, k, em, window, W, H, out.detach(), rng, seed=step)

        # ---- refresh the coarse error map used to steer crop sampling -----------
        if stage.crop is not None and step % 40 == 0:
            with torch.no_grad():
                lw, lh = 64, max(32, int(round(64 * H / W / 8)) * 8)
                low = model.render(lw, lh, background=bg)
                err_map_np = (low - get_target(lw, lh)).abs().mean(dim=-1).cpu().numpy()

        rec = {
            "step": step, "stage": stage.name, "width": W, "height": H,
            "n_splats": model.n, "loss": float(loss.detach()), **parts,
        }
        history.append(rec)
        if step in snap_set:
            take_snapshot(step)

        if step % cfg.log_every == 0 or step == cfg.steps:
            emit("running", step=step, loss=float(loss.detach()), n_splats=model.n, stage=stage.name,
                 elapsed=round(time.time() - t_start, 1))
        if ckpt_path is not None and (step % cfg.checkpoint_every == 0 or step == cfg.steps):
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "step": step, "model": model.state_dict(), "optimizer": opt.state_dict(),
                "rng": rng.bit_generator.state, "history": history[-500:], "schedule_sig": schedule_sig,
            }, ckpt_path)

    # ---- final full-resolution render ----------------------------------------
    with torch.no_grad():
        final = model.render(tw, th, background=bg)
    final = final.clamp(0, 1)
    mse = ((final - target_full) ** 2).mean().item()
    metrics = {
        "psnr": round(-10.0 * math.log10(max(mse, 1e-12)), 2),
        "ssim": round(float(ssim(final, target_full).item()), 4) if min(th, tw) >= 16 else None,
        "l1": round(float((final - target_full).abs().mean().item()), 5),
        "steps_completed": history[-1]["step"] if history else 0,
        "n_splats": model.n,
        "width": tw, "height": th,
        "stopped_early": stopped_early,
        "elapsed_seconds": round(time.time() - t_start, 2),
        "mode": "reconstruction",
    }
    img = Image.fromarray((final.cpu().numpy() * 255.0 + 0.5).astype(np.uint8), mode="RGB")
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        img.save(output_path)
    emit("completed", step=metrics["steps_completed"], metrics=metrics)
    return ReconstructionResult(image=img, tensor=final.cpu(), metrics=metrics, history=history,
                                model_state=model.state_dict(), elapsed_seconds=metrics["elapsed_seconds"],
                                snapshots=snapshots)
