"""Differentiable image losses: L1, SSIM, MS-SSIM, gradient / edge detail losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def l1_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred - target).abs().mean()


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, channels: int = 3,
                     device=None, dtype=torch.float32) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    k = (g[:, None] * g[None, :]).expand(channels, 1, window_size, window_size).contiguous()
    return k


def ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Mean SSIM for (H,W,3) images in [0,1]."""
    x = pred.permute(2, 0, 1).unsqueeze(0)
    y = target.permute(2, 0, 1).unsqueeze(0)
    k = _gaussian_window(window_size, sigma, 3, pred.device, pred.dtype)
    pad = window_size // 2
    f = lambda t: F.conv2d(t, k, padding=pad, groups=3)  # noqa: E731
    mu_x, mu_y = f(x), f(y)
    sig_x = f(x * x) - mu_x * mu_x
    sig_y = f(y * y) - mu_y * mu_y
    sig_xy = f(x * y) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2)
    return (num / den).mean()


def ssim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 1.0 - ssim(pred, target)


def ms_ssim(pred: torch.Tensor, target: torch.Tensor, weights: tuple[float, ...] = (0.45, 0.3, 0.25)) -> torch.Tensor:
    """Simplified multi-scale SSIM (downsampling by average pooling)."""
    total = 0.0
    x, y = pred, target
    for w in weights:
        total = total + w * ssim(x, y)
        if min(x.shape[0], x.shape[1]) < 33:
            break
        x = F.avg_pool2d(x.permute(2, 0, 1).unsqueeze(0), 2).squeeze(0).permute(1, 2, 0)
        y = F.avg_pool2d(y.permute(2, 0, 1).unsqueeze(0), 2).squeeze(0).permute(1, 2, 0)
    return total


def _sobel(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    t = x.permute(2, 0, 1).unsqueeze(0)
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=x.device, dtype=x.dtype)
    ky = kx.t()
    kx = kx.expand(3, 1, 3, 3).contiguous()
    ky = ky.expand(3, 1, 3, 3).contiguous()
    gx = F.conv2d(t, kx, padding=1, groups=3).squeeze(0).permute(1, 2, 0)
    gy = F.conv2d(t, ky, padding=1, groups=3).squeeze(0).permute(1, 2, 0)
    return gx, gy


def gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L1 between Sobel gradient magnitudes (encourages edges / detail)."""
    px, py = _sobel(pred)
    tx, ty = _sobel(target)
    mp = torch.sqrt(px * px + py * py + 1e-8)
    mt = torch.sqrt(tx * tx + ty * ty + 1e-8)
    return (mp - mt).abs().mean()


def high_frequency_loss(pred: torch.Tensor, target: torch.Tensor, sigma: float = 1.5) -> torch.Tensor:
    """L1 on the high-pass residual (blur-subtracted) — focuses on fine detail."""
    def hp(img: torch.Tensor) -> torch.Tensor:
        t = img.permute(2, 0, 1).unsqueeze(0)
        ksize = int(sigma * 6) | 1
        coords = torch.arange(ksize, device=img.device, dtype=img.dtype) - ksize // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        k = (g[:, None] * g[None, :]).expand(3, 1, ksize, ksize).contiguous()
        blur = F.conv2d(t, k, padding=ksize // 2, groups=3).squeeze(0).permute(1, 2, 0)
        return img - blur

    return (hp(pred) - hp(target)).abs().mean()


def reconstruction_loss(pred: torch.Tensor, target: torch.Tensor, *, w_l1: float = 0.8, w_ssim: float = 0.2,
                        w_grad: float = 0.0, w_hf: float = 0.0) -> tuple[torch.Tensor, dict[str, float]]:
    """Composite reconstruction objective returning (loss, detached component dict)."""
    l1 = l1_loss(pred, target)
    loss = w_l1 * l1
    parts = {"l1": float(l1.detach())}
    if w_ssim > 0:
        sl = ssim_loss(pred, target)
        loss = loss + w_ssim * sl
        parts["ssim_loss"] = float(sl.detach())
    if w_grad > 0:
        gl = gradient_loss(pred, target)
        loss = loss + w_grad * gl
        parts["grad"] = float(gl.detach())
    if w_hf > 0:
        hl = high_frequency_loss(pred, target)
        loss = loss + w_hf * hl
        parts["hf"] = float(hl.detach())
    return loss, parts


def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = ((pred - target) ** 2).mean().item()
    return float(-10.0 * torch.log10(torch.tensor(max(mse, 1e-12))).item())


def ssim_batch(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Mean SSIM for a batch of (B,H,W,3) images in [0,1]."""
    x = pred.permute(0, 3, 1, 2)
    y = target.permute(0, 3, 1, 2)
    k = _gaussian_window(window_size, sigma, 3, pred.device, pred.dtype)
    pad = window_size // 2
    f = lambda t: F.conv2d(t, k, padding=pad, groups=3)  # noqa: E731
    mu_x, mu_y = f(x), f(y)
    sig_x = f(x * x) - mu_x * mu_x
    sig_y = f(y * y) - mu_y * mu_y
    sig_xy = f(x * y) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2)
    return (num / den).mean()
