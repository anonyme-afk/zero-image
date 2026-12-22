"""Sparse Adam optimiser with per-primitive step counts.

Only the primitives touched by the current view are updated (as in the reference
methodology): momentum buffers exist for every primitive, but the update is applied to the
selected indices only, using per-primitive bias correction counts.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch


class SparseAdam:
    def __init__(self, params: Sequence[torch.Tensor], lrs: Sequence[float], betas: tuple[float, float] = (0.9, 0.99),
                 eps: float = 1e-8):
        if len(params) != len(lrs):
            raise ValueError("params and lrs must have the same length")
        self.params = list(params)
        self.lrs = [float(v) for v in lrs]
        self.b1, self.b2 = betas
        self.eps = eps
        n = self.params[0].shape[0]
        for p in self.params:
            if p.shape[0] != n:
                raise ValueError("all parameters must share the primitive dimension")
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.cnt = torch.zeros(n, device=self.params[0].device, dtype=torch.float32)

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self, idx: torch.Tensor | None = None, *, decay: float = 1.0,
             lr_mults: Sequence[float] | None = None) -> None:
        """Apply one Adam update to all primitives (idx=None) or to the selected rows."""
        dev = self.params[0].device
        if idx is None:
            cnt = self.cnt + 1.0
            c1 = 1.0 - self.b1 ** cnt
            c2 = 1.0 - self.b2 ** cnt
            for j, (p, m, v) in enumerate(zip(self.params, self.m, self.v)):
                if p.grad is None:
                    continue
                g = p.grad
                lr = self.lrs[j] * decay * (lr_mults[j] if lr_mults is not None else 1.0)
                m.mul_(self.b1).add_(g, alpha=1.0 - self.b1)
                v.mul_(self.b2).addcmul_(g, g, value=1.0 - self.b2)
                sh = (-1,) + (1,) * (g.dim() - 1)
                p.addcdiv_(m / c1.view(sh), (v / c2.view(sh)).sqrt().add_(self.eps), value=-lr)
            self.cnt = cnt.to(dev)
        else:
            if idx.numel() == 0:
                return
            self.cnt[idx] += 1.0
            cnt = self.cnt[idx]
            c1 = (1.0 - self.b1 ** cnt).view(-1, 1)
            c2 = (1.0 - self.b2 ** cnt).view(-1, 1)
            for j, (p, m, v) in enumerate(zip(self.params, self.m, self.v)):
                if p.grad is None:
                    continue
                g = p.grad[idx]
                lr = self.lrs[j] * decay * (lr_mults[j] if lr_mults is not None else 1.0)
                mj = m[idx]
                vj = v[idx]
                mj = self.b1 * mj + (1.0 - self.b1) * g
                vj = self.b2 * vj + (1.0 - self.b2) * g * g
                m[idx] = mj
                v[idx] = vj
                if g.dim() == 1:
                    step = (mj / c1.squeeze(1)) / ((vj / c2.squeeze(1)).sqrt() + self.eps)
                else:
                    step = (mj / c1) / ((vj / c2).sqrt() + self.eps)
                p[idx] -= lr * step

    # ------------------------------------------------------------- checkpointing
    def state_dict(self) -> dict[str, Any]:
        return {
            "lrs": self.lrs, "betas": [self.b1, self.b2], "eps": self.eps,
            "m": [t.detach().cpu().clone() for t in self.m],
            "v": [t.detach().cpu().clone() for t in self.v],
            "cnt": self.cnt.detach().cpu().clone(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.lrs = list(state["lrs"])
        self.b1, self.b2 = state["betas"]
        self.eps = state["eps"]
        for i, (m, v) in enumerate(zip(state["m"], state["v"])):
            n = min(m.shape[0], self.m[i].shape[0])
            self.m[i][:n] = m[:n].to(self.m[i].device)
            self.v[i][:n] = v[:n].to(self.v[i].device)
        cnt = state["cnt"]
        n = min(cnt.shape[0], self.cnt.shape[0])
        self.cnt[:n] = cnt[:n].to(self.cnt.device)
