import math
import torch
import pytest
from zero_image.engine.rasterizer import render_gaussians, select_visible


def _params(n=5, seed=0):
    torch.manual_seed(seed)
    pos = torch.rand(n, 2, requires_grad=True)
    ls = torch.empty(n, 2).uniform_(math.log(0.02), math.log(0.08)).requires_grad_(True)
    rot = (torch.rand(n) * math.pi).requires_grad_(True)
    col = torch.randn(n, 3, requires_grad=True)
    amp = torch.randn(n, requires_grad=True)
    return pos, ls, rot, col, amp


def test_output_shape_and_range():
    p = _params()
    out = render_gaussians(*p, 32, 24, background=(0.1, 0.2, 0.3))
    assert out.shape == (24, 32, 3)
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_empty_primitives_returns_background():
    z = torch.zeros(0, 2)
    out = render_gaussians(z, torch.zeros(0, 2), torch.zeros(0), torch.zeros(0, 3), torch.zeros(0), 8, 8,
                           background=(0.2, 0.4, 0.6))
    assert torch.allclose(out[..., 0], torch.tensor(0.2), atol=1e-6)


def test_window_matches_full_render():
    p = _params(6, seed=3)
    full = render_gaussians(*p, 32, 32)
    win = render_gaussians(*p, 32, 32, window=(8, 4, 12, 10))
    assert torch.allclose(full[4:14, 8:20], win, atol=1e-5)


def test_gradients_match_finite_difference():
    p = _params(4, seed=1)
    torch.manual_seed(5)
    tg = torch.rand(20, 20, 3)

    def loss_fn():
        out = render_gaussians(*p, 20, 20, background=(0.3, 0.3, 0.3))
        return ((out - tg) ** 2).mean()

    loss_fn().backward()
    for tensor in p:
        flat = tensor.view(-1)
        g = tensor.grad.view(-1)
        for i in range(min(3, flat.numel())):
            eps = 1e-3
            with torch.no_grad():
                orig = flat[i].item()
                flat[i] = orig + eps
                lp = loss_fn().item()
                flat[i] = orig - eps
                lm = loss_fn().item()
                flat[i] = orig
            num = (lp - lm) / (2 * eps)
            ana = g[i].item()
            if abs(num) + abs(ana) > 2e-4:
                assert abs(num - ana) / max(1e-9, abs(num) + abs(ana)) < 0.08


def test_select_visible_window():
    pos = torch.tensor([[0.1, 0.1], [0.9, 0.9]])
    ls = torch.full((2, 2), math.log(0.01))
    idx = select_visible(pos, ls, 100, 100, window=(0, 0, 30, 30))
    assert idx.tolist() == [0]
    assert select_visible(pos, ls, 100, 100, None).tolist() == [0, 1]
