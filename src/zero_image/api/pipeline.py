"""High-level ZERO-IMAGE API: generation, reconstruction, refinement, upscaling, editing.

All generation goes through the Gaussian-Latent Diffusion engine (learned models + our
differentiable Gaussian rasteriser + splat refinement).  There is no external image
generation API and no procedural/template fallback: if the trained model is missing, the
API reports an explicit error/status.
"""

from __future__ import annotations

import base64
import io
import os
import re
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from zero_image.assets.store import AssetStore
from zero_image.engine.config import GenerationConfig, normalize_format, normalize_quality
from zero_image.engine.errors import (AssetNotFoundError, ConfigError, EngineError, JobNotFoundError,
                                      PathSecurityError, ZeroImageError)
from zero_image.generation.reconstruction import ReconstructionConfig, reconstruct_image as run_reconstruction
from zero_image.generation.refinement import RefinementConfig, refine_image as run_refinement
from zero_image.generation.text_to_image import REFINE_TIERS, TextToImageConfig, TextToImageEngine
from zero_image.jobs.manager import Job, JobManager

_ASSET_ID_RE = re.compile(r"^[a-z]+_[0-9]{10,16}_[0-9a-f]{8}$")


# ----------------------------------------------------------------- photometric edits
def _parse_edit_ops(instructions: str) -> list[tuple[str, float]]:
    t = instructions.lower()
    ops: list[tuple[str, float]] = []

    def has(*words: str) -> bool:
        return any(w in t for w in words)

    if has("black and white", "black-and-white", "grayscale", "greyscale", "monochrome", "noir"):
        ops.append(("saturation", 0.0))
    if has("sepia", "vintage", "old photo"):
        ops.append(("sepia", 1.0))
    if has("invert", "negative"):
        ops.append(("invert", 1.0))
    if has("darker", "darken", "night", "nighttime", "dim", "gloomy"):
        ops.append(("brightness", -0.12))
        ops.append(("temperature", -0.15))
    if has("brighter", "brighten", "lighter", "lighten"):
        ops.append(("brightness", 0.10))
    if has("warmer", "warm", "golden", "orange"):
        ops.append(("temperature", 0.35))
    if has("cooler", "cool", "blue tone", "colder"):
        ops.append(("temperature", -0.35))
    if has("more colorful", "more colourful", "vibrant", "saturate", "vivid"):
        ops.append(("saturation", 1.35))
    if has("pastel", "soft", "muted"):
        ops.append(("saturation", 0.75))
        ops.append(("lift", 0.08))
    if has("contrast", "dramatic"):
        ops.append(("contrast", 1.25))
    if has("blur", "dreamy", "soft focus"):
        ops.append(("blur", 2.0))
    if has("sharpen", "crisp", "more detail"):
        ops.append(("sharpen", 0.8))
    return ops


def _apply_ops(rgb: np.ndarray, ops: list[tuple[str, float]]) -> np.ndarray:
    """rgb float32 (H,W,3) in [0,1]."""
    x = rgb.copy()
    for op, v in ops:
        if op == "saturation":
            lum = (0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2])[..., None]
            x = lum + (x - lum) * v
        elif op == "brightness":
            x = x + v
        elif op == "temperature":
            x[..., 0] += 0.10 * v
            x[..., 2] -= 0.10 * v
        elif op == "lift":
            x = x + v * (1 - x)
        elif op == "contrast":
            x = (x - 0.5) * v + 0.5
        elif op == "sepia":
            lum = (0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2])[..., None]
            sep = lum * np.array([1.07, 0.74, 0.43], dtype=np.float32)[None, None, :]
            x = x * (1 - v) + sep * v
        elif op == "invert":
            x = 1 - x
        elif op == "blur":
            x = cv2.GaussianBlur(x, (0, 0), float(v))
        elif op == "sharpen":
            blur = cv2.GaussianBlur(x, (0, 0), 1.2)
            x = x + (x - blur) * v
        x = np.clip(x, 0.0, 1.0)
    return x.astype(np.float32)


class ZeroImageAPI:
    def __init__(self, output_dir: str | Path | None = None, experiment_dir: str | Path | None = None,
                 max_workers: int = 1, device: str = "cpu"):
        self.output_dir = Path(output_dir or os.environ.get("ZERO_IMAGE_OUTPUT_DIR", "outputs"))
        self.experiment_dir = Path(experiment_dir or os.environ.get("ZERO_IMAGE_MODEL_DIR", "experiments/ae"))
        self.device = device
        self.store = AssetStore(self.output_dir)
        self.jobs = JobManager(max_workers=max_workers)
        self.engine = TextToImageEngine(self.experiment_dir, device=device)

    # ------------------------------------------------------------------ inputs
    def _allowed_input_roots(self) -> list[Path]:
        roots = [self.store.root, Path.cwd().resolve()]
        env = os.environ.get("ZERO_IMAGE_ALLOWED_INPUT_DIRS", "")
        for part in env.split(os.pathsep):
            if part.strip():
                roots.append(Path(part).expanduser().resolve())
        return roots

    def load_input_image(self, input_image: str | Image.Image) -> Image.Image:
        if isinstance(input_image, Image.Image):
            return input_image.convert("RGB")
        if not isinstance(input_image, str) or not input_image.strip():
            raise ConfigError("input_image must be an asset id, a data URL, or a path inside the allowed input directories")
        s = input_image.strip()
        if s.startswith("data:image"):
            try:
                b64 = s.split(",", 1)[1]
                return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
            except Exception as exc:  # noqa: BLE001
                raise ConfigError("invalid data URL image") from exc
        if _ASSET_ID_RE.match(s):
            return self.store.load_image(s)
        p = Path(s).expanduser().resolve()
        if not any(p == r or r in p.parents for r in self._allowed_input_roots()):
            raise PathSecurityError(
                "input_image path is outside the allowed directories (set ZERO_IMAGE_ALLOWED_INPUT_DIRS to allow it)"
            )
        if not p.exists() or not p.is_file():
            raise AssetNotFoundError(f"input image not found: {s}")
        try:
            return Image.open(p).convert("RGB")
        except Exception as exc:  # noqa: BLE001
            raise ConfigError(f"cannot read input image: {exc}") from exc

    # ------------------------------------------------------------------ status
    def get_engine_status(self) -> dict[str, Any]:
        st = self.engine.status()
        try:
            import psutil
            vm = psutil.virtual_memory()
            mem = {"total_gb": round(vm.total / 1e9, 2), "available_gb": round(vm.available / 1e9, 2), "percent": vm.percent}
        except Exception:  # noqa: BLE001
            mem = None
        status = {
            "engine": "ZERO-IMAGE Gaussian-Latent Diffusion",
            "available": bool(st.get("available")),
            "model": st,
            "capabilities": {
                "generate_image": bool(st.get("available")),
                "edit_image": "photometric edits only (no image-conditioned generative model)",
                "upscale_image": True,
                "reconstruct_image": True,
                "refine_image": True,
            },
            "hardware": {
                "cuda_available": bool(torch.cuda.is_available()),
                "device": self.device,
                "torch": torch.__version__,
                "memory": mem,
            },
            "jobs": {"active": self.jobs.active(), "recent": self.jobs.recent(5)},
            "missing_dependencies": st.get("missing", []),
            "output_dir": str(self.store.root),
        }
        if not status["available"]:
            status["message"] = ("The text-to-image model is not trained/available. No fallback generator exists. "
                                 "Run scripts/train_ae.py then scripts/train_diffusion.py.")
        return status

    # ---------------------------------------------------------------- generate
    def _task_generate(self, cfg: GenerationConfig, job: Job, progress, cancel) -> dict[str, Any]:
        tcfg = TextToImageConfig(
            prompt=cfg.effective_prompt(), width=cfg.width, height=cfg.height, quality=cfg.quality,
            seed=cfg.seed, ddim_steps=cfg.ddim_steps, guidance=cfg.guidance, refine=cfg.refine,
            device=self.device, cancel_event=cancel, progress_callback=progress,
        )
        res = self.engine.generate(tcfg)
        record = self.store.save_image(res.image, cfg.output_format, {
            "kind": "generate", "config": cfg.to_dict(), "metrics": res.metrics,
        }, kind="gen")
        coarse = None
        if res.coarse_image is not None:
            crec = self.store.save_image(res.coarse_image, "png", {"kind": "coarse_generated"}, kind="coarse")
            coarse = {"id": crec["id"], "path": crec["path"]}
        return {"asset": record, "coarse": coarse, "metrics": res.metrics}

    def generate_image(self, params: dict[str, Any], *, wait: bool = True, timeout: float | None = None) -> dict[str, Any]:
        cfg = GenerationConfig.from_dict(params)
        job = self.jobs.submit("generate_image", cfg.to_dict(),
                               lambda j, p, c: self._task_generate(cfg, j, p, c))
        if not wait:
            return job.to_dict()
        job = self.jobs.wait(job.id, timeout=timeout)
        return job.to_dict(include_messages=True)

    # -------------------------------------------------------------- reconstruct
    def reconstruct_image(self, params: dict[str, Any], *, wait: bool = True, timeout: float | None = None) -> dict[str, Any]:
        if not isinstance(params, dict):
            raise ConfigError("parameters must be an object")
        img = self.load_input_image(params.get("input_image"))
        steps = int(params.get("steps", 300))
        n_initial = int(params.get("n_initial", 800))
        n_max = int(params.get("n_max", 4000))
        seed = int(params.get("seed", 7))
        fmt = normalize_format(params.get("output_format"))
        if not (1 <= steps <= 5000) or not (16 <= n_initial <= 50000) or not (n_initial <= n_max <= 60000):
            raise ConfigError("invalid reconstruction parameters (steps 1..5000, 16<=n_initial<=n_max<=60000)")

        def task(job, progress, cancel):
            cfg = ReconstructionConfig(steps=steps, n_initial=n_initial, n_max=n_max, seed=seed,
                                       device=self.device, cancel_event=cancel, progress_callback=progress)
            res = run_reconstruction(img, cfg)
            rec = self.store.save_image(res.image, fmt, {"kind": "reconstruct", "metrics": res.metrics}, kind="recon")
            return {"asset": rec, "metrics": res.metrics}

        job = self.jobs.submit("reconstruct_image", {"steps": steps, "n_initial": n_initial, "n_max": n_max, "seed": seed}, task)
        if not wait:
            return job.to_dict()
        return self.jobs.wait(job.id, timeout=timeout).to_dict(include_messages=True)

    # ------------------------------------------------------------------ refine
    def refine_image(self, params: dict[str, Any], *, wait: bool = True, timeout: float | None = None) -> dict[str, Any]:
        img = self.load_input_image(params.get("input_image"))
        quality = normalize_quality(params.get("quality"))
        fmt = normalize_format(params.get("output_format"))
        seed = int(params.get("seed", 0))
        width = int(params.get("width", img.width))
        height = int(params.get("height", img.height))
        tier = REFINE_TIERS[quality] or {"steps": 40, "n_initial": 600, "n_max": 2000, "sharpness": 1.0}

        def task(job, progress, cancel):
            cfg = RefinementConfig(width=width, height=height, steps=int(tier["steps"]), n_initial=int(tier["n_initial"]),
                                   n_max=int(tier["n_max"]), sharpness=float(tier["sharpness"]), seed=seed,
                                   device=self.device, cancel_event=cancel, progress_callback=progress)
            res = run_refinement(img, cfg)
            rec = self.store.save_image(res.image, fmt, {"kind": "refine", "metrics": res.metrics}, kind="refine")
            return {"asset": rec, "metrics": res.metrics}

        job = self.jobs.submit("refine_image", {"quality": quality, "seed": seed, "width": width, "height": height}, task)
        if not wait:
            return job.to_dict()
        return self.jobs.wait(job.id, timeout=timeout).to_dict(include_messages=True)

    # ----------------------------------------------------------------- upscale
    def upscale_image(self, params: dict[str, Any], *, wait: bool = True, timeout: float | None = None) -> dict[str, Any]:
        img = self.load_input_image(params.get("input_image"))
        scale = float(params.get("scale", 2.0))
        if not (1.25 <= scale <= 4.0):
            raise ConfigError("scale must be between 1.25 and 4")
        quality = normalize_quality(params.get("quality"))
        fmt = normalize_format(params.get("output_format"))
        W, H = int(round(img.width * scale / 8) * 8), int(round(img.height * scale / 8) * 8)
        if W > 2048 or H > 2048:
            raise ConfigError("upscaled size exceeds 2048 px; choose a smaller scale")
        seed = int(params.get("seed", 0))

        def task(job, progress, cancel):
            if quality == "draft":
                out = img.resize((W, H), Image.LANCZOS)
                metrics = {"method": "lanczos_resize", "width": W, "height": H, "scale": scale}
            else:
                tier = REFINE_TIERS[quality]
                cfg = RefinementConfig(width=W, height=H, steps=int(tier["steps"]), n_initial=int(tier["n_initial"]),
                                       n_max=int(tier["n_max"]), sharpness=float(tier["sharpness"]) * 1.15, seed=seed,
                                       device=self.device, cancel_event=cancel, progress_callback=progress)
                res = run_refinement(img, cfg)
                out = res.image
                metrics = {"method": "splat_optimisation_super_resolution", "scale": scale, **res.metrics}
            rec = self.store.save_image(out, fmt, {"kind": "upscale", "metrics": metrics}, kind="upscale")
            return {"asset": rec, "metrics": metrics}

        job = self.jobs.submit("upscale_image", {"scale": scale, "quality": quality}, task)
        if not wait:
            return job.to_dict()
        return self.jobs.wait(job.id, timeout=timeout).to_dict(include_messages=True)

    # -------------------------------------------------------------------- edit
    def edit_image(self, params: dict[str, Any], *, wait: bool = True, timeout: float | None = None) -> dict[str, Any]:
        img = self.load_input_image(params.get("input_image"))
        instructions = params.get("instructions")
        if not isinstance(instructions, str) or not instructions.strip():
            raise ConfigError("instructions must be a non-empty string")
        fmt = normalize_format(params.get("output_format"))
        ops = _parse_edit_ops(instructions)
        if not ops:
            raise EngineError(
                "Unsupported edit instruction. The current engine has no image-conditioned generative model, "
                "so semantic edits (add/remove/replace objects) are not available. Supported photometric edits: "
                "darker/night, brighter, warmer, cooler, black and white, sepia, vibrant, pastel, contrast, blur, sharpen, invert."
            )
        mask_img = None
        if params.get("mask"):
            mask_img = self.load_input_image(params["mask"]).convert("L").resize(img.size)

        def task(job, progress, cancel):
            progress({"status": "running", "stage": "edit"})
            arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
            out = _apply_ops(arr, ops)
            if mask_img is not None:
                m = np.asarray(mask_img, dtype=np.float32)[..., None] / 255.0
                m = cv2.GaussianBlur(m[..., 0], (0, 0), 2.0)[..., None]
                out = arr * (1 - m) + out * m
            pil = Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))
            rec = self.store.save_image(pil, fmt, {"kind": "edit", "instructions": instructions,
                                                   "ops": [list(o) for o in ops], "masked": mask_img is not None}, kind="edit")
            return {"asset": rec, "metrics": {"ops": [list(o) for o in ops], "masked": mask_img is not None}}

        job = self.jobs.submit("edit_image", {"instructions": instructions}, task)
        if not wait:
            return job.to_dict()
        return self.jobs.wait(job.id, timeout=timeout).to_dict(include_messages=True)

    # ------------------------------------------------------------------- jobs
    def get_generation_status(self, job_id: str) -> dict[str, Any]:
        return self.jobs.get(job_id).to_dict(include_messages=True)

    def cancel_generation(self, job_id: str) -> dict[str, Any]:
        return self.jobs.cancel(job_id)

    def list_generated_images(self, limit: int = 50, offset: int = 0) -> dict[str, Any]:
        items = self.store.list(limit=limit, offset=offset)
        return {"count": len(items), "images": items}
