"""Training loops for the Gaussian-splat autoencoder and the latent diffusion transformer."""

from __future__ import annotations

import copy
import json
import math
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from zero_image.engine.errors import JobCancelledError
from zero_image.optimization.losses import ssim_batch
from zero_image.training.dataset import ImageTextDataset
from zero_image.training.models import (
    Diffusion,
    GaussianSplatAutoencoder,
    LatentDiT,
    TextEncoder,
    render_patches_batch,
    render_splats_batch,
)
from zero_image.training.tokenizer import SimpleTokenizer


def _log(path: Path, rec: dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _grid_from_batch(imgs: torch.Tensor, n: int = 4) -> Image.Image:
    """imgs (B,H,W,3) → horizontal strip of the first n images."""
    arr = (imgs[:n].clamp(0, 1).detach().cpu().numpy() * 255 + 0.5).astype(np.uint8)
    strip = np.concatenate(list(arr), axis=1)
    return Image.fromarray(strip)


def compute_latent_stats(ae: GaussianSplatAutoencoder, dataset: ImageTextDataset, batch: int = 64) -> dict[str, torch.Tensor]:
    ae.eval()
    zs = []
    with torch.no_grad():
        for i in range(0, len(dataset.train_idx), batch):
            idx = dataset.train_idx[i:i + batch]
            x = dataset.images[idx].float().permute(0, 3, 1, 2) / 255.0
            zs.append(ae.encode(x).reshape(-1, ae.latent_dim))
    z = torch.cat(zs, 0)
    return {"mean": z.mean(0), "std": z.std(0).clamp_min(1e-3)}


# ----------------------------------------------------------------------------- AE training
def train_autoencoder(
    dataset: ImageTextDataset,
    out_dir: str | Path,
    *,
    steps: int = 1800,
    batch: int = 12,
    lr: float = 2e-3,
    seed: int = 0,
    patch_fraction: float = 0.7,
    log_every: int = 25,
    val_every: int = 200,
    save_every: int = 200,
    resume: bool = False,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Stage 1: train the local patch splat codec (8x8 patch -> latent -> 4 splats -> raster).
    Stage 2: joint full-image fine-tuning through the global rasteriser."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "ae_train_log.jsonl"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = GaussianSplatAutoencoder()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    start_step = 1
    ckpt = out / "ae.pt"
    if resume and ckpt.exists():
        st = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        rng.bit_generator.state = st["rng"]
        start_step = st["step"] + 1

    def lr_at(step: int) -> float:
        warm = min(1.0, step / 30.0)
        prog = step / max(1, steps)
        return lr * warm * (0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * prog)))

    patch_steps = int(steps * patch_fraction)
    t0 = time.time()
    last_val: dict[str, Any] = {}
    for step in range(start_step, steps + 1):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("autoencoder training cancelled")
        model.train()
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        imgs = dataset.sample_batch(batch, rng)  # (B,3,64,64)
        opt.zero_grad(set_to_none=True)
        if step <= patch_steps:
            # ---- local patch codec stage (fast, dense signal) --------------------
            patches = model.patchify(imgs)  # (B,N,192)
            B, N, _ = patches.shape
            z = model.codec.encode_patches(patches.reshape(B * N, 1, -1))
            sp = model.codec.decode_patches(z)
            rec = render_patches_batch(sp, B * N, 8).reshape(B, N, 8, 8, 3)
            tgt = patches.reshape(B, N, 8, 8, 3)
            l1 = (rec - tgt).abs().mean()
            loss = l1
            ssim_term = (1.0 - ssim_batch(rec.reshape(B * N, 8, 8, 3), tgt.reshape(B * N, 8, 8, 3))) if step % 5 == 0 else None
            if ssim_term is not None:
                loss = loss + 0.2 * ssim_term
            mode = "patch"
        else:
            # ---- global fine-tuning through the full rasteriser ------------------
            z, splats = model(imgs)
            recon = render_splats_batch(splats, batch, 64, 64, background=0.5)
            target = imgs.permute(0, 2, 3, 1)
            l1 = (recon - target).abs().mean()
            ssim_term = 1.0 - ssim_batch(recon, target)
            loss = 0.8 * l1 + 0.2 * ssim_term + 1e-4 * z.pow(2).mean()
            mode = "full"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if step % log_every == 0 or step == 1:
            rec_log = {"step": step, "mode": mode, "loss": round(float(loss.detach()), 4),
                       "l1": round(float(l1.detach()), 4), "elapsed": round(time.time() - t0, 1)}
            if ssim_term is not None:
                rec_log["ssim"] = round(1.0 - float(ssim_term.detach()), 4)
            _log(log_path, rec_log)
            if progress_callback:
                progress_callback({"type": "ae", **rec_log})
        if step % val_every == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                vi = dataset.val_idx[:8]
                vx = dataset.images[vi].float().permute(0, 3, 1, 2) / 255.0
                vz, vsp = model(vx)
                vr = render_splats_batch(vsp, len(vi), 64, 64, background=0.5)
                vt = vx.permute(0, 2, 3, 1)
                mse = ((vr - vt) ** 2).mean().item()
                psnr = -10 * math.log10(max(mse, 1e-12))
                ssim_v = float(ssim_batch(vr, vt))
            last_val = {"step": step, "val_psnr": round(psnr, 2), "val_ssim": round(ssim_v, 4)}
            _log(log_path, last_val)
            grid = Image.new("RGB", (64 * 8, 128))
            grid.paste(_grid_from_batch(vt, 8), (0, 0))
            grid.paste(_grid_from_batch(vr, 8), (0, 64))
            grid.save(out / f"ae_val_{step:05d}.png")
        if step % save_every == 0 or step == steps:
            torch.save({"step": step, "model": model.state_dict(), "optimizer": opt.state_dict(),
                        "rng": rng.bit_generator.state,
                        "config": {"steps": steps, "batch": batch, "lr": lr, "seed": seed,
                                   "patch_fraction": patch_fraction}}, ckpt)
    stats = compute_latent_stats(model, dataset)
    torch.save(stats, out / "latent_stats.pt")
    summary = {"steps": steps, "final_checkpoint": str(ckpt), "last_val": last_val, "elapsed": round(time.time() - t0, 1)}
    (out / "ae_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ------------------------------------------------------------------------ diffusion training
def _ema_update(ema: dict[str, torch.Tensor], model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                ema[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
            else:
                ema[k] = v.detach().clone()


def train_diffusion(
    dataset: ImageTextDataset,
    tokenizer: SimpleTokenizer,
    out_dir: str | Path,
    *,
    steps: int = 3000,
    batch: int = 32,
    lr: float = 3e-4,
    seed: int = 0,
    cond_drop: float = 0.1,
    log_every: int = 25,
    val_every: int = 500,
    save_every: int = 500,
    resume: bool = False,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "diffusion_train_log.jsonl"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    ae = GaussianSplatAutoencoder()
    ae_state = torch.load(out / "ae.pt", map_location="cpu", weights_only=False)
    ae.load_state_dict(ae_state["model"])
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)
    stats = torch.load(out / "latent_stats.pt", map_location="cpu", weights_only=False)
    z_mean, z_std = stats["mean"], stats["std"]

    text_encoder = TextEncoder(vocab_size=tokenizer.vocab_size, n_hash=tokenizer.n_hash,
                               n_hashes_per_token=tokenizer.n_hashes_per_token)
    dit = LatentDiT(tokens=64, latent_dim=ae.latent_dim, d=128, layers=4, heads=4, cond_dim=text_encoder.cond_dim)
    params = list(text_encoder.parameters()) + list(dit.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    diff = Diffusion(T=1000, schedule="cosine")

    ema_text = {k: v.detach().clone() for k, v in text_encoder.state_dict().items()}
    ema_dit = {k: v.detach().clone() for k, v in dit.state_dict().items()}
    start_step = 1
    ckpt = out / "diffusion.pt"
    if resume and ckpt.exists():
        st = torch.load(ckpt, map_location="cpu", weights_only=False)
        text_encoder.load_state_dict(st["text_encoder"])
        dit.load_state_dict(st["dit"])
        opt.load_state_dict(st["optimizer"])
        ema_text, ema_dit = st["ema_text"], st["ema_dit"]
        rng.bit_generator.state = st["rng"]
        start_step = st["step"] + 1

    # fixed validation prompts (from the validation split captions)
    val_prompts: list[str] = []
    for vi in dataset.val_idx[:16]:
        val_prompts.append(dataset.captions[int(vi)][0])
        if len(val_prompts) >= 8:
            break

    def sample_grid(tag: str) -> None:
        tenc = TextEncoder(vocab_size=tokenizer.vocab_size, n_hash=tokenizer.n_hash,
                           n_hashes_per_token=tokenizer.n_hashes_per_token)
        tenc.load_state_dict(ema_text)
        dmodel = LatentDiT(tokens=64, latent_dim=ae.latent_dim, d=128, layers=4, heads=4, cond_dim=text_encoder.cond_dim)
        dmodel.load_state_dict(ema_dit)
        tenc.eval()
        dmodel.eval()
        ids, hs, mask = tokenizer.encode_batch(val_prompts)
        with torch.no_grad():
            cond = tenc(ids, hs, mask)
            z = diff.ddim_sample(dmodel, cond, steps=25, seed=1234, shape=(len(val_prompts), 64, ae.latent_dim), guidance=1.5)
            z = z * z_std + z_mean
            sp = ae.decode(z)
            imgs = render_splats_batch(sp, len(val_prompts), 64, 64, background=0.5)
        Image.fromarray((imgs.clamp(0, 1).numpy() * 255 + 0.5).astype(np.uint8)[0]).save(out / f"diffusion_sample_{tag}.png")
        _grid_from_batch(imgs, len(val_prompts)).save(out / f"diffusion_grid_{tag}.png")
        (out / f"diffusion_prompts_{tag}.json").write_text(json.dumps(val_prompts, indent=2), encoding="utf-8")

    t0 = time.time()
    last_val: dict[str, Any] = {}
    for step in range(start_step, steps + 1):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("diffusion training cancelled")
        text_encoder.train()
        dit.train()
        imgs, caps = dataset.sample_batch(batch, rng, return_captions=True)
        ids, hs, mask = tokenizer.encode_batch(caps)
        with torch.no_grad():
            z = ae.encode(imgs)
            z_norm = (z - z_mean) / z_std
        t = torch.randint(0, diff.T, (batch,), generator=torch.Generator().manual_seed(seed + step))
        eps = torch.randn(z_norm.shape, generator=torch.Generator().manual_seed(seed * 7919 + step))
        z_t = diff.q_sample(z_norm, t, eps)
        cond = text_encoder(ids, hs, mask)
        drop = torch.rand(batch, generator=torch.Generator().manual_seed(seed + 13 * step)) < cond_drop
        cond_in = cond.clone()
        cond_in[drop] = 0.0
        pred = dit(z_t, t, cond_in)
        loss = F.mse_loss(pred, eps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        decay = min(0.995, (1 + step) / (10 + step))
        _ema_update(ema_text, text_encoder, decay)
        _ema_update(ema_dit, dit, decay)
        if step % log_every == 0 or step == 1:
            rec = {"step": step, "loss": round(float(loss), 5), "elapsed": round(time.time() - t0, 1)}
            _log(log_path, rec)
            if progress_callback:
                progress_callback({"type": "diffusion", **rec})
        if step % val_every == 0 or step == steps:
            sample_grid(f"{step:05d}")
            last_val = {"step": step, "val_mse_loss": round(float(loss), 5)}
            _log(log_path, last_val)
        if step % save_every == 0 or step == steps:
            torch.save({
                "step": step, "text_encoder": text_encoder.state_dict(), "dit": dit.state_dict(),
                "optimizer": opt.state_dict(), "ema_text": ema_text, "ema_dit": ema_dit,
                "rng": rng.bit_generator.state,
                "config": {"steps": steps, "batch": batch, "lr": lr, "seed": seed, "cond_drop": cond_drop},
            }, ckpt)
    summary = {"steps": steps, "final_checkpoint": str(ckpt), "last_val": last_val, "elapsed": round(time.time() - t0, 1)}
    (out / "diffusion_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
