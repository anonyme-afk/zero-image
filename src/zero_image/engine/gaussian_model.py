"""Gaussian primitive model: parameter storage, initialisation, clamps and checkpoints."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

LOG_SCALE_MIN = math.log(0.00025)
LOG_SCALE_MAX = math.log(0.05)
AMP_MAX = 3.0


@dataclass
class GaussianModelConfig:
    capacity: int = 60000
    log_scale_min: float = LOG_SCALE_MIN
    log_scale_max: float = LOG_SCALE_MAX
    amp_max: float = AMP_MAX
    pos_clamp: float = 0.2


class GaussianModel:
    """A capacity-bounded set of 2D Gaussian primitives (9 parameters each).

    Only the first ``n`` rows are active.  All five tensors are leaf tensors with
    ``requires_grad=True`` so gradients flow through :func:`render_gaussians`.
    """

    PARAM_NAMES = ("pos", "log_scale", "rot", "color_logit", "opacity_logit")

    def __init__(self, capacity: int = 60000, device: str | torch.device = "cpu", dtype=torch.float32,
                 log_scale_min: float = LOG_SCALE_MIN, log_scale_max: float = LOG_SCALE_MAX,
                 amp_max: float = AMP_MAX, pos_clamp: float = 0.2):
        self.capacity = int(capacity)
        self.device = torch.device(device)
        self.dtype = dtype
        self.log_scale_min = log_scale_min
        self.log_scale_max = log_scale_max
        self.amp_max = amp_max
        self.pos_clamp = pos_clamp
        self.n = 0
        self.pos = torch.zeros(self.capacity, 2, device=self.device, dtype=dtype)
        self.log_scale = torch.zeros(self.capacity, 2, device=self.device, dtype=dtype)
        self.rot = torch.zeros(self.capacity, device=self.device, dtype=dtype)
        self.color_logit = torch.zeros(self.capacity, 3, device=self.device, dtype=dtype)
        self.opacity_logit = torch.zeros(self.capacity, device=self.device, dtype=dtype)
        for p in self.params():
            p.requires_grad_(True)

    # ------------------------------------------------------------------ params
    def params(self) -> list[torch.Tensor]:
        return [self.pos, self.log_scale, self.rot, self.color_logit, self.opacity_logit]

    def active(self) -> tuple[torch.Tensor, ...]:
        n = self.n
        return self.pos[:n], self.log_scale[:n], self.rot[:n], self.color_logit[:n], self.opacity_logit[:n]

    def numel_active(self) -> int:
        return self.n * 9

    # ----------------------------------------------------------- initialisation
    @torch.no_grad()
    def init_random(self, n: int, seed: int = 0, *, scale_range: tuple[float, float] | None = None,
                    pos_range: tuple[float, float] = (-0.02, 1.02), amp_logit: float = -2.0) -> None:
        """Random-initialise ``n`` primitives (pure noise state)."""
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        n = int(min(n, self.capacity))
        lo, hi = scale_range if scale_range is not None else (math.log(0.012), math.log(0.05))
        self.pos[:n] = torch.empty(n, 2).uniform_(pos_range[0], pos_range[1], generator=gen).to(self.device)
        ls = torch.empty(n, 2).uniform_(lo, hi, generator=gen)
        self.log_scale[:n] = ls.to(self.device)
        self.rot[:n] = (torch.rand(n, generator=gen) * math.pi).to(self.device)
        col = torch.rand(n, 3, generator=gen).clamp(0.03, 0.97)
        self.color_logit[:n] = torch.logit(col).to(self.device)
        self.opacity_logit[:n] = amp_logit
        self.n = n

    @torch.no_grad()
    def init_from_image(self, image: torch.Tensor, n: int, seed: int = 0, *, amp_logit: float = -1.0,
                        scale_px: float = 1.4) -> None:
        """Initialise primitives from an RGB image tensor (H,W,3 in [0,1]).

        Used to start the refinement stage from a generated coarse image: positions are
        sampled uniformly, colours come from the image, scales are small Gaussian dabs.
        """
        h, w = image.shape[0], image.shape[1]
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        n = int(min(n, self.capacity))
        idx = torch.randint(0, h * w, (n,), generator=gen)
        ys = (idx // w).float() + torch.rand(n, generator=gen)
        xs = (idx % w).float() + torch.rand(n, generator=gen)
        self.pos[:n, 0] = (xs / w).to(self.device)
        self.pos[:n, 1] = (ys / h).to(self.device)
        cols = image.reshape(-1, 3)[idx].clamp(0.02, 0.98)
        self.color_logit[:n] = torch.logit(cols).to(self.device)
        ls = math.log(scale_px / max(w, 1)) + torch.randn(n, 2, generator=gen) * 0.2
        self.log_scale[:n] = ls.to(self.device)
        self.rot[:n] = (torch.rand(n, generator=gen) * math.pi).to(self.device)
        self.opacity_logit[:n] = amp_logit
        self.n = n

    # ------------------------------------------------------------------- edits
    @torch.no_grad()
    def add_blobs(self, pos: torch.Tensor, color_logit: torch.Tensor, log_scale: torch.Tensor,
                  rot: torch.Tensor, opacity_logit: torch.Tensor) -> int:
        k = int(pos.shape[0])
        if self.n + k > self.capacity:
            k = self.capacity - self.n
            if k <= 0:
                return 0
            pos, color_logit, log_scale, rot, opacity_logit = (
                pos[:k], color_logit[:k], log_scale[:k], rot[:k], opacity_logit[:k])
        s = slice(self.n, self.n + k)
        self.pos[s] = pos.to(self.device, self.dtype)
        self.color_logit[s] = color_logit.to(self.device, self.dtype)
        self.log_scale[s] = log_scale.to(self.device, self.dtype)
        self.rot[s] = rot.to(self.device, self.dtype)
        self.opacity_logit[s] = opacity_logit.to(self.device, self.dtype)
        self.n += k
        return k

    @torch.no_grad()
    def clamp_(self) -> None:
        n = self.n
        self.pos[:n].clamp_(-self.pos_clamp, 1.0 + self.pos_clamp)
        self.log_scale[:n].clamp_(self.log_scale_min, self.log_scale_max)
        self.opacity_logit[:n].clamp_(-12.0, 12.0)
        self.color_logit[:n].clamp_(-12.0, 12.0)

    # ------------------------------------------------------------- serialisation
    def state_dict(self) -> dict[str, Any]:
        n = self.n
        return {
            "n": n,
            "capacity": self.capacity,
            "pos": self.pos[:n].detach().cpu().clone(),
            "log_scale": self.log_scale[:n].detach().cpu().clone(),
            "rot": self.rot[:n].detach().cpu().clone(),
            "color_logit": self.color_logit[:n].detach().cpu().clone(),
            "opacity_logit": self.opacity_logit[:n].detach().cpu().clone(),
            "config": {
                "log_scale_min": self.log_scale_min, "log_scale_max": self.log_scale_max,
                "amp_max": self.amp_max, "pos_clamp": self.pos_clamp,
            },
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        n = int(state["n"])
        if n > self.capacity:
            raise ValueError(f"checkpoint has {n} primitives but capacity is {self.capacity}")
        with torch.no_grad():
            for name in self.PARAM_NAMES:
                getattr(self, name)[:n] = state[name].to(self.device, self.dtype)
        self.n = n
        cfg = state.get("config", {})
        for k in ("log_scale_min", "log_scale_max", "amp_max", "pos_clamp"):
            if k in cfg:
                setattr(self, k, cfg[k])

    def summary(self) -> dict[str, Any]:
        return {"n": self.n, "capacity": self.capacity, "device": str(self.device), "params": self.numel_active()}

    # --------------------------------------------------------------- pixel export
    @torch.no_grad()
    def render(self, width: int, height: int, background=(0.5, 0.5, 0.5), window=None) -> torch.Tensor:
        from zero_image.engine.rasterizer import render_gaussians

        return render_gaussians(
            self.pos[: self.n], self.log_scale[: self.n], self.rot[: self.n],
            self.color_logit[: self.n], self.opacity_logit[: self.n],
            width, height, background=background, max_opacity=self.amp_max, window=window,
        )
