"""Mode B — text-to-image generation with the Gaussian-Latent Diffusion engine.

    prompt → tokenizer → from-scratch text encoder → condition c
    z_T ~ N(0, I) → DDIM sampling with the latent DiT → z_0 (8×8×32)
    z_0 → splat decoder (trained through the rasteriser) → 256 Gaussian primitives
    primitives → our differentiable Gaussian rasteriser → 64×64 coarse raster
    coarse raster → splat refinement (optimisation, no reference image) → final raster

No reference image, no external service, no pretrained image generator is involved.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
from PIL import Image

from zero_image.engine.errors import ConfigError, EngineError, JobCancelledError
from zero_image.generation.reconstruction import resize_target, to_rgb_tensor
from zero_image.generation.refinement import RefinementConfig, refine_image
from zero_image.training.models import (
    Diffusion,
    GaussianSplatAutoencoder,
    LatentDiT,
    TextEncoder,
    render_splats_batch,
)
from zero_image.training.tokenizer import SimpleTokenizer

# Refinement work per quality tier (real work performed, not just a label).
REFINE_TIERS: dict[str, dict[str, Any] | None] = {
    "draft": None,
    "fast": {"steps": 30, "n_initial": 500, "n_max": 1500, "sharpness": 0.8},
    "balanced": {"steps": 70, "n_initial": 800, "n_max": 3000, "sharpness": 1.0},
    "high": {"steps": 120, "n_initial": 1000, "n_max": 5000, "sharpness": 1.1},
    "ultra": {"steps": 180, "n_initial": 1300, "n_max": 7000, "sharpness": 1.2},
}


@dataclass
class TextToImageConfig:
    prompt: str
    width: int = 512
    height: int = 512
    quality: str = "balanced"
    seed: int = 0
    ddim_steps: int = 30
    guidance: float = 1.5
    refine: bool = True
    device: str = "cpu"
    max_seconds: float | None = None
    cancel_event: threading.Event | None = None
    progress_callback: Callable[[dict[str, Any]], None] | None = None


@dataclass
class GenerationResult:
    image: Image.Image
    tensor: torch.Tensor
    coarse_image: Image.Image | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


class TextToImageEngine:
    def __init__(self, experiment_dir: str | Path = "experiments/ae", device: str = "cpu"):
        self.dir = Path(experiment_dir)
        self.device = device
        self._loaded = False
        self.tokenizer: SimpleTokenizer | None = None
        self.text_encoder: TextEncoder | None = None
        self.dit: LatentDiT | None = None
        self.ae: GaussianSplatAutoencoder | None = None
        self.diffusion = Diffusion(T=1000, schedule="cosine")
        self.z_mean: torch.Tensor | None = None
        self.z_std: torch.Tensor | None = None
        self.meta: dict[str, Any] = {}

    # ------------------------------------------------------------------ status
    def _required_files(self) -> dict[str, Path]:
        return {
            "tokenizer": self.dir / "tokenizer.json",
            "autoencoder": self.dir / "ae.pt",
            "latent_stats": self.dir / "latent_stats.pt",
            "diffusion": self.dir / "diffusion.pt",
        }

    def status(self) -> dict[str, Any]:
        files = self._required_files()
        missing = [k for k, p in files.items() if not p.exists()]
        info: dict[str, Any] = {
            "available": len(missing) == 0,
            "missing": missing,
            "experiment_dir": str(self.dir),
            "loaded": self._loaded,
            "architecture": "Gaussian-Latent Diffusion (splat autoencoder + latent DiT + differentiable rasteriser + refinement)",
        }
        if not missing:
            try:
                if not self.meta:
                    ae_st = torch.load(files["autoencoder"], map_location="cpu", weights_only=False)
                    df_st = torch.load(files["diffusion"], map_location="cpu", weights_only=False)
                    self.meta = {"ae_step": ae_st.get("step"), "diffusion_step": df_st.get("step")}
                info.update(self.meta)
            except Exception as exc:  # noqa: BLE001
                info["error"] = str(exc)
        return info

    # -------------------------------------------------------------------- load
    def load(self) -> None:
        if self._loaded:
            return
        files = self._required_files()
        missing = [k for k, p in files.items() if not p.exists()]
        if missing:
            raise EngineError(
                "ZERO-IMAGE text-to-image model is not available: missing " + ", ".join(missing) +
                f" in {self.dir}. Train the autoencoder (scripts/train_ae.py) and the diffusion model "
                "(scripts/train_diffusion.py) first. No fallback image generator exists."
            )
        self.tokenizer = SimpleTokenizer.load(files["tokenizer"])
        ae_st = torch.load(files["autoencoder"], map_location="cpu", weights_only=False)
        self.ae = GaussianSplatAutoencoder()
        self.ae.load_state_dict(ae_st["model"])
        self.ae.eval()
        stats = torch.load(files["latent_stats"], map_location="cpu", weights_only=False)
        self.z_mean, self.z_std = stats["mean"], stats["std"]
        df_st = torch.load(files["diffusion"], map_location="cpu", weights_only=False)
        self.text_encoder = TextEncoder(vocab_size=self.tokenizer.vocab_size, n_hash=self.tokenizer.n_hash,
                                        n_hashes_per_token=self.tokenizer.n_hashes_per_token)
        self.text_encoder.load_state_dict(df_st.get("ema_text", df_st["text_encoder"]))
        self.dit = LatentDiT(tokens=64, latent_dim=self.ae.latent_dim, d=128, layers=4, heads=4,
                             cond_dim=self.text_encoder.cond_dim)
        self.dit.load_state_dict(df_st.get("ema_dit", df_st["dit"]))
        self.text_encoder.eval()
        self.dit.eval()
        self.meta = {"ae_step": ae_st.get("step"), "diffusion_step": df_st.get("step")}
        self._loaded = True

    # ---------------------------------------------------------------- generate
    def generate(self, cfg: TextToImageConfig) -> GenerationResult:
        if not isinstance(cfg.prompt, str) or not cfg.prompt.strip():
            raise ConfigError("prompt must be a non-empty string")
        quality = (cfg.quality or "balanced").lower()
        if quality not in REFINE_TIERS:
            raise ConfigError(f"Unsupported quality {cfg.quality!r}. Valid: {', '.join(REFINE_TIERS)}")
        self.load()
        t0 = time.time()
        timings: dict[str, float] = {}

        def emit(status: str, **kw: Any) -> None:
            if cfg.progress_callback is not None:
                try:
                    cfg.progress_callback({"status": status, **kw})
                except Exception:  # noqa: BLE001
                    pass

        emit("sampling", stage="text_encode")
        t = time.time()
        ids, hs, mask = self.tokenizer.encode_batch([cfg.prompt])
        with torch.no_grad():
            cond = self.text_encoder(ids, hs, mask)
        timings["text_encode"] = round(time.time() - t, 3)
        if cfg.cancel_event is not None and cfg.cancel_event.is_set():
            raise JobCancelledError("generation cancelled")

        t = time.time()
        z = self.diffusion.ddim_sample(self.dit, cond, steps=int(cfg.ddim_steps), seed=int(cfg.seed),
                                       shape=(1, 64, self.ae.latent_dim), guidance=float(cfg.guidance))
        timings["sampling"] = round(time.time() - t, 2)
        if cfg.cancel_event is not None and cfg.cancel_event.is_set():
            raise JobCancelledError("generation cancelled")

        t = time.time()
        with torch.no_grad():
            z = z * self.z_std + self.z_mean
            splats = self.ae.decode(z)
            coarse = render_splats_batch(splats, 1, 64, 64, background=0.5)[0].clamp(0, 1)
        timings["decode_render"] = round(time.time() - t, 3)
        coarse_img = Image.fromarray((coarse.numpy() * 255 + 0.5).astype("uint8"), mode="RGB")

        W, H = int(cfg.width), int(cfg.height)
        tier = REFINE_TIERS[quality]
        if cfg.refine and tier is not None:
            rcfg = RefinementConfig(width=W, height=H, seed=int(cfg.seed) + 7, device=cfg.device,
                                    steps=int(tier["steps"]), n_initial=int(tier["n_initial"]),
                                    n_max=int(tier["n_max"]), sharpness=float(tier["sharpness"]),
                                    max_seconds=cfg.max_seconds, cancel_event=cfg.cancel_event,
                                    progress_callback=lambda p: emit("refining", **{k: v for k, v in p.items() if k != "status"}))
            emit("refining", stage="refinement")
            rr = refine_image(coarse, rcfg)
            final_t = rr.tensor
            final_img = rr.image
            refine_metrics = rr.metrics
        else:
            final_t = resize_target(coarse, W, H)
            final_img = Image.fromarray((final_t.numpy() * 255 + 0.5).astype("uint8"), mode="RGB")
            refine_metrics = {"steps": 0, "n_splats": 256, "note": "no refinement (draft/coarse upscale)"}
        timings["refinement"] = refine_metrics.get("elapsed_seconds", 0.0)
        timings["total"] = round(time.time() - t0, 2)
        metrics = {
            "prompt": cfg.prompt, "width": W, "height": H, "quality": quality, "seed": int(cfg.seed),
            "ddim_steps": int(cfg.ddim_steps), "guidance": float(cfg.guidance),
            "coarse_size": 64, "coarse_splats": 256, "refinement": refine_metrics, "timings": timings,
            "model": {"ae_step": self.meta.get("ae_step"), "diffusion_step": self.meta.get("diffusion_step")},
            "mode": "text_to_image",
        }
        emit("completed", metrics=metrics)
        return GenerationResult(image=final_img, tensor=final_t.cpu(), coarse_image=coarse_img, metrics=metrics)
