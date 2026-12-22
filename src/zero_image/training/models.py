"""From-scratch neural models (matmul/attention only — no Conv2d on this CPU):

* ``TextEncoder`` — word + character-trigram-hash embeddings, transformer blocks, pooled
  conditioning vector.
* ``GaussianSplatAutoencoder`` — patch-transformer encoder → 8×8 latent grid → per-cell
  splat decoder → differentiable Gaussian rasteriser.
* ``LatentDiT`` — diffusion transformer over the 64 latent tokens with adaLN-Zero
  conditioning.
* ``Diffusion`` — DDPM schedule, q_sample, DDIM sampler with classifier-free guidance.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from zero_image.engine.rasterizer import render_gaussians


# ----------------------------------------------------------------------- building blocks
class AttnBlock(nn.Module):
    def __init__(self, d: int, heads: int = 4, mlp_mult: int = 2):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d * mlp_mult)
        self.fc2 = nn.Linear(d * mlp_mult, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv(self.ln1(x)).view(B, L, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        a = a.transpose(1, 2).reshape(B, L, D)
        x = x + self.proj(a)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


# ---------------------------------------------------------------------------- text encoder
class TextEncoder(nn.Module):
    def __init__(self, vocab_size: int, n_hash: int = 2048, d: int = 64, layers: int = 2, heads: int = 4,
                 cond_dim: int = 128, max_len: int = 16, n_hashes_per_token: int = 2):
        super().__init__()
        self.word_emb = nn.Embedding(vocab_size, d, padding_idx=0)
        self.hash_emb = nn.Embedding(n_hash, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([AttnBlock(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.proj = nn.Linear(d, cond_dim)
        self.cond_dim = cond_dim
        self.n_hashes_per_token = n_hashes_per_token

    def forward(self, ids: torch.Tensor, hashes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, L = ids.shape
        e = self.word_emb(ids) + self.hash_emb(hashes).mean(dim=2)
        e = e + self.pos(torch.arange(L, device=ids.device))[None]
        e = e * mask.unsqueeze(-1)
        for blk in self.blocks:
            e = blk(e)
        e = e * mask.unsqueeze(-1)
        pooled = e.sum(1) / mask.sum(1, keepdim=True).clamp(min=1).float()
        return self.proj(self.ln(pooled))


# --------------------------------------------------------------------- splat autoencoder
class LocalPatchSplatCodec(nn.Module):
    """Learned representation: 8x8 RGB patch → 32-d latent → 4 Gaussian primitives.

    Trained end-to-end through the differentiable rasteriser on local patches (fast, dense
    gradient signal), then used globally by ``GaussianSplatAutoencoder``.
    """

    def __init__(self, patch: int = 8, d: int = 96, latent_dim: int = 32, splats_per_patch: int = 4,
                 scale_lo: float = 0.10, scale_hi: float = 0.32):
        super().__init__()
        self.patch = patch
        self.latent_dim = latent_dim
        self.splats_per_patch = splats_per_patch
        self.scale_lo, self.scale_hi = scale_lo, scale_hi
        pd = patch * patch * 3
        self.encoder = nn.Sequential(nn.Linear(pd, d), nn.GELU(), nn.Linear(d, 64), nn.GELU(), nn.Linear(64, latent_dim))
        self.dec1 = nn.Linear(latent_dim, 64)
        self.dec2 = nn.Linear(64, splats_per_patch * 8)
        nn.init.normal_(self.dec1.weight, 0.0, 0.2)
        nn.init.normal_(self.dec2.weight, 0.0, 0.4)
        nn.init.zeros_(self.dec2.bias)
        self.raw_scale = 2.0
        # structured 2x2 anchor layout so the M splats start covering the patch
        if splats_per_patch == 4:
            anchors = torch.tensor([[0.28, 0.28], [0.72, 0.28], [0.28, 0.72], [0.72, 0.72]])
        else:
            g = int(math.ceil(math.sqrt(splats_per_patch)))
            ys, xs = torch.meshgrid(torch.linspace(0.25, 0.75, g), torch.linspace(0.25, 0.75, g), indexing="ij")
            anchors = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=1)[:splats_per_patch]
        self.register_buffer("anchors", anchors)

    def encode_patches(self, patches: torch.Tensor) -> torch.Tensor:
        return self.encoder(patches)

    def decode_patches(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        P, K, _ = z.shape
        M = self.splats_per_patch
        raw = self.dec2(F.gelu(self.dec1(z))).view(P, K, M, 8) * self.raw_scale
        dx = (self.anchors[None, None, :, 0] + 0.38 * torch.tanh(raw[..., 0])).clamp(0.02, 0.98)
        dy = (self.anchors[None, None, :, 1] + 0.38 * torch.tanh(raw[..., 1])).clamp(0.02, 0.98)
        scale = self.scale_lo + (self.scale_hi - self.scale_lo) * torch.sigmoid(raw[..., 2])
        ls = torch.log(scale)
        rot = torch.sigmoid(raw[..., 3]) * math.pi
        color = raw[..., 4:7]
        opacity = raw[..., 7] * 2.0
        flat = lambda t: t.reshape(P * K * M, *t.shape[3:])  # noqa: E731
        return {
            "pos": torch.stack([flat(dx), flat(dy)], dim=-1),
            "log_scale": torch.stack([flat(ls), flat(ls)], dim=-1),
            "rot": flat(rot),
            "color_logit": flat(color),
            "opacity_logit": flat(opacity),
        }


def render_patches_batch(splats: dict[str, torch.Tensor], n_patches: int, patch: int = 8,
                         background: float = 0.5, amp_max: float = 3.0) -> torch.Tensor:
    """Render one set of local splats per patch, tiled horizontally in a single rasteriser call.
    Returns (n_patches, patch, patch, 3)."""
    K = splats["pos"].shape[0] // n_patches
    dev = splats["pos"].device
    tidx = torch.arange(n_patches, device=dev).repeat_interleave(K).float()
    pos = torch.stack([(splats["pos"][:, 0] + tidx) / n_patches, splats["pos"][:, 1]], dim=1)
    ls = splats["log_scale"] - math.log(n_patches)
    out = render_gaussians(pos, ls, splats["rot"], splats["color_logit"], splats["opacity_logit"],
                           patch * n_patches, patch, background=(background, background, background), max_opacity=amp_max)
    return out.view(patch, n_patches, patch, 3).permute(1, 0, 2, 3).contiguous()


class GaussianSplatAutoencoder(nn.Module):
    """Gaussian-splat autoencoder: image → 8x8 latent grid (32-d per cell) → 256 splats → rasteriser."""

    def __init__(self, img_size: int = 64, patch: int = 8, d: int = 96, enc_layers: int = 0, heads: int = 4,
                 latent_dim: int = 32, splats_per_cell: int = 4, grid: int = 8,
                 scale_lo: float = 0.10, scale_hi: float = 0.32):
        super().__init__()
        self.img_size = img_size
        self.patch = patch
        self.grid = grid
        self.n_tokens = (img_size // patch) ** 2
        self.latent_dim = latent_dim
        self.splats_per_cell = splats_per_cell
        self.scale_lo, self.scale_hi = scale_lo, scale_hi
        self.codec = LocalPatchSplatCodec(patch, d, latent_dim, splats_per_cell, scale_lo, scale_hi)
        cy, cx = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
        self.register_buffer("cell_xy", torch.stack([cx.reshape(-1), cy.reshape(-1)], dim=1).float())

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        p = self.patch
        return x.view(B, C, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5).reshape(B, (H // p) * (W // p), C * p * p)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.codec.encode_patches(self.patchify(x))  # (B, 64, latent_dim)

    def decode(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        B, K, _ = z.shape
        M, G = self.splats_per_cell, self.grid
        local = self.codec.decode_patches(z.reshape(B * K, 1, -1))
        cx = self.cell_xy[:, 0].view(1, K, 1).expand(B, K, M).reshape(-1)
        cy = self.cell_xy[:, 1].view(1, K, 1).expand(B, K, M).reshape(-1)
        lx = local["pos"][:, 0]
        ly = local["pos"][:, 1]
        return {
            "pos": torch.stack([(cx + lx) / G, (cy + ly) / G], dim=-1),
            "log_scale": local["log_scale"] - math.log(G),
            "rot": local["rot"],
            "color_logit": local["color_logit"],
            "opacity_logit": local["opacity_logit"],
        }

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        return z, self.decode(z)


def render_splats_batch(splats: dict[str, torch.Tensor], batch: int, width: int, height: int,
                        background: float = 0.5, amp_max: float = 3.0) -> torch.Tensor:
    """Render a batch of splat sets by tiling them horizontally on one canvas (one rasteriser call)."""
    K = splats["pos"].shape[0] // batch
    dev = splats["pos"].device
    bidx = torch.arange(batch, device=dev).repeat_interleave(K).float()
    pos = torch.stack([(splats["pos"][:, 0] + bidx) / batch, splats["pos"][:, 1]], dim=1)
    ls = splats["log_scale"] - math.log(batch)
    out = render_gaussians(pos, ls, splats["rot"], splats["color_logit"], splats["opacity_logit"],
                           width * batch, height, background=(background, background, background), max_opacity=amp_max)
    return out.view(height, batch, width, 3).permute(1, 0, 2, 3).contiguous()


# ------------------------------------------------------------------------------ latent DiT
def sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half))
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class DiTBlock(nn.Module):
    def __init__(self, d: int, heads: int = 4, cond_dim: int = 256, mlp_mult: int = 4):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        self.ln1 = nn.LayerNorm(d, elementwise_affine=False)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d, elementwise_affine=False)
        self.fc1 = nn.Linear(d, d * mlp_mult)
        self.fc2 = nn.Linear(d * mlp_mult, d)
        self.ada = nn.Linear(cond_dim, 6 * d)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        s1, b1, g1, s2, b2, g2 = self.ada(c).chunk(6, dim=-1)
        h = self.ln1(x) * (1 + s1[:, None]) + b1[:, None]
        qkv = self.qkv(h).view(B, L, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2]).transpose(1, 2).reshape(B, L, D)
        x = x + g1[:, None] * self.proj(a)
        h = self.ln2(x) * (1 + s2[:, None]) + b2[:, None]
        x = x + g2[:, None] * self.fc2(F.gelu(self.fc1(h)))
        return x


class LatentDiT(nn.Module):
    def __init__(self, tokens: int = 64, latent_dim: int = 32, d: int = 128, layers: int = 4, heads: int = 4,
                 cond_dim: int = 128, time_dim: int = 128):
        super().__init__()
        self.tokens, self.latent_dim = tokens, latent_dim
        self.in_proj = nn.Linear(latent_dim, d)
        self.pos = nn.Parameter(torch.randn(1, tokens, d) * 0.02)
        self.time_dim = time_dim
        self.t_mlp = nn.Sequential(nn.Linear(time_dim, 256), nn.SiLU(), nn.Linear(256, 256))
        self.c_proj = nn.Linear(cond_dim, 256)
        self.blocks = nn.ModuleList([DiTBlock(d, heads, 256) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, latent_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        temb = sinusoidal_embedding(t, self.time_dim)
        c = F.silu(self.t_mlp(temb) + self.c_proj(cond))
        h = self.in_proj(x) + self.pos
        for blk in self.blocks:
            h = blk(h, c)
        return self.out(self.ln(h))


# -------------------------------------------------------------------------------- diffusion
class Diffusion:
    def __init__(self, T: int = 1000, schedule: str = "cosine"):
        self.T = T
        if schedule == "cosine":
            s = 0.008
            steps = torch.arange(T + 1, dtype=torch.float64)
            f = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
            alphas_cumprod = f / f[0]
            betas = (1 - alphas_cumprod[1:] / alphas_cumprod[:-1]).clamp(1e-4, 0.999).float()
        else:
            betas = torch.linspace(1e-4, 0.02, T)
        self.betas = betas
        self.alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_ac = self.alphas_cumprod.sqrt()
        self.sqrt_1mac = (1.0 - self.alphas_cumprod).sqrt()

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        a = self.sqrt_ac[t].view(-1, *([1] * (x0.dim() - 1)))
        b = self.sqrt_1mac[t].view(-1, *([1] * (x0.dim() - 1)))
        return a * x0 + b * eps

    @torch.no_grad()
    def ddim_sample(self, model: nn.Module, cond: torch.Tensor, *, steps: int = 40, seed: int = 0,
                    shape: tuple[int, ...] = (64, 32), guidance: float = 1.5, cond_drop: torch.Tensor | None = None,
                    device: str = "cpu") -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        x = torch.randn(shape, generator=g).to(device)
        timesteps = torch.linspace(self.T - 1, 0, steps).long().tolist()
        for i, ts in enumerate(timesteps):
            t = torch.full((x.shape[0],), ts, dtype=torch.long, device=device)
            eps = model(x, t, cond)
            if guidance > 1.0:
                null_cond = torch.zeros_like(cond) if cond_drop is None else cond_drop
                eps_u = model(x, t, null_cond)
                eps = eps_u + guidance * (eps - eps_u)
            a_t = self.alphas_cumprod[ts].to(device)
            a_prev = self.alphas_cumprod[timesteps[i + 1]].to(device) if i + 1 < len(timesteps) else torch.tensor(1.0, device=device)
            x0 = ((x - self.sqrt_1mac[ts].to(device) * eps) / self.sqrt_ac[ts].to(device)).clamp(-4.0, 4.0)
            x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
        return x
