"""Generation configuration for the Gaussian-Latent Diffusion engine."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Any

from zero_image.engine.errors import ConfigError

# Quality tiers define *actual work performed* by the refinement stage.
QUALITY_TIERS: dict[str, dict[str, Any] | None] = {
    "draft": None,  # no refinement: 64x64 coarse raster bicubic-upscaled
    "fast": {"refine_steps": 30, "n_initial": 500, "n_max": 1500, "sharpness": 0.8},
    "balanced": {"refine_steps": 70, "n_initial": 800, "n_max": 3000, "sharpness": 1.0},
    "high": {"refine_steps": 120, "n_initial": 1000, "n_max": 5000, "sharpness": 1.1},
    "ultra": {"refine_steps": 180, "n_initial": 1300, "n_max": 7000, "sharpness": 1.2},
}
QUALITY_NAMES = tuple(QUALITY_TIERS.keys())
OUTPUT_FORMATS = ("png", "jpeg", "webp")
ASPECT_RATIOS: dict[str, tuple[int, int]] = {
    "1:1": (1, 1), "4:3": (4, 3), "3:4": (3, 4), "3:2": (3, 2), "2:3": (2, 3),
    "16:9": (16, 9), "9:16": (9, 16), "21:9": (21, 9), "2:1": (2, 1),
}
MIN_SIZE = 64
MAX_SIZE = 1536
_PROMPT_RE = re.compile(r"^[A-Za-z0-9 _\-.,;:!?'\"()\[\]/&+#%$@*=]{0,4000}$")


def normalize_quality(quality: str | None) -> str:
    q = (quality or "balanced").strip().lower()
    q = {"low": "draft", "medium": "balanced", "med": "balanced", "best": "ultra", "hd": "high"}.get(q, q)
    if q not in QUALITY_TIERS:
        raise ConfigError(f"Unsupported quality {quality!r}. Valid: {', '.join(QUALITY_NAMES)}")
    return q


def normalize_format(fmt: str | None) -> str:
    f = (fmt or "png").strip().lower()
    if f == "jpg":
        f = "jpeg"
    if f not in OUTPUT_FORMATS:
        raise ConfigError(f"Unsupported output_format {fmt!r}. Valid: png, jpeg, webp")
    return f


def _check_dim(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be an integer, got {value!r}")
    iv = int(value)
    if iv != value:
        raise ConfigError(f"{name} must be an integer, got {value!r}")
    if iv < MIN_SIZE or iv > MAX_SIZE:
        raise ConfigError(f"{name} must be between {MIN_SIZE} and {MAX_SIZE}, got {iv}")
    return iv - (iv % 8)


def resolve_dimensions(width: int | None, height: int | None, aspect_ratio: str | None) -> tuple[int, int]:
    if aspect_ratio and not (width and height):
        ar = aspect_ratio.strip().lower().replace("x", ":").replace("/", ":")
        if ar not in ASPECT_RATIOS:
            raise ConfigError(f"Unsupported aspect_ratio {aspect_ratio!r}. Valid: {', '.join(ASPECT_RATIOS)}")
        rw, rh = ASPECT_RATIOS[ar]
        base = 512
        if width and not height:
            w = _check_dim("width", width)
            h = int(round(w * rh / rw / 8.0)) * 8
        elif height and not width:
            h = _check_dim("height", height)
            w = int(round(h * rw / rh / 8.0)) * 8
        elif rw >= rh:
            w, h = base, int(round(base * rh / rw / 8.0)) * 8
        else:
            h, w = base, int(round(base * rw / rh / 8.0)) * 8
        return max(MIN_SIZE, min(MAX_SIZE, w)), max(MIN_SIZE, min(MAX_SIZE, h))
    w = _check_dim("width", width if width is not None else 512)
    h = _check_dim("height", height if height is not None else 512)
    return w, h


@dataclass
class GenerationConfig:
    prompt: str
    width: int = 512
    height: int = 512
    quality: str = "balanced"
    seed: int = 0
    output_format: str = "png"
    refine: bool = True
    ddim_steps: int = 30
    guidance: float = 1.5
    style: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GenerationConfig":
        if not isinstance(data, dict):
            raise ConfigError("Generation parameters must be an object")
        prompt = data.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ConfigError("prompt must be a non-empty string")
        prompt = prompt.strip()
        if len(prompt) > 4000:
            raise ConfigError("prompt is too long (max 4000 characters)")
        if not _PROMPT_RE.match(prompt):
            raise ConfigError("prompt contains unsupported control characters")
        if data.get("negative_prompt"):
            raise ConfigError("negative_prompt is not supported by this model (it has no negative conditioning); omit it")
        if data.get("steps") is not None:
            raise ConfigError("'steps' is not a parameter of the diffusion engine; use 'ddim_steps' (1..200)")
        width, height = resolve_dimensions(data.get("width"), data.get("height"), data.get("aspect_ratio") or data.get("aspect"))
        quality = normalize_quality(data.get("quality"))
        fmt = normalize_format(data.get("output_format"))
        seed = data.get("seed", 0)
        if isinstance(seed, bool) or not isinstance(seed, (int, float)) or int(seed) != seed:
            raise ConfigError(f"seed must be an integer, got {seed!r}")
        seed = int(seed)
        if seed < 0 or seed > 2**32 - 1:
            raise ConfigError("seed must be between 0 and 4294967295")
        ddim_steps = data.get("ddim_steps", 30)
        if not isinstance(ddim_steps, int) or not (1 <= ddim_steps <= 200):
            raise ConfigError("ddim_steps must be an integer between 1 and 200")
        guidance = float(data.get("guidance", 1.5))
        if not (0.0 <= guidance <= 10.0):
            raise ConfigError("guidance must be between 0 and 10")
        style = data.get("style")
        if style is not None and (not isinstance(style, str) or len(style) > 120):
            raise ConfigError("style must be a short string")
        known = {"prompt", "width", "height", "aspect_ratio", "aspect", "quality", "seed", "output_format",
                 "refine", "ddim_steps", "guidance", "style", "negative_prompt", "steps"}
        extra = {k: v for k, v in data.items() if k not in known}
        if extra:
            raise ConfigError(f"Unsupported parameters: {', '.join(sorted(extra))}")
        return cls(prompt=prompt, width=width, height=height, quality=quality, seed=seed, output_format=fmt,
                   refine=bool(data.get("refine", True)), ddim_steps=ddim_steps, guidance=guidance, style=style)

    def effective_prompt(self) -> str:
        """Style guidance is applied as a conditioning suffix to the prompt."""
        if self.style:
            return f"{self.prompt}, {self.style} style"
        return self.prompt

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
