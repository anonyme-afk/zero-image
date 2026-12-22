import math
import torch
from zero_image.engine.gaussian_model import GaussianModel
from zero_image.engine.rasterizer import render_gaussians
from zero_image.optimization.adam_optimizer import SparseAdam
from zero_image.optimization.losses import l1_loss, ssim, psnr


def test_model_random_init_and_state_roundtrip():
    m = GaussianModel(capacity=64)
    m.init_random(10, seed=3)
    assert m.n == 10
    sd = m.state_dict()
    m2 = GaussianModel(capacity=64)
    m2.load_state_dict(sd)
    assert m2.n == 10
    assert torch.allclose(m.pos[:10], m2.pos[:10])


def test_model_init_from_image():
    img = torch.rand(16, 16, 3)
    m = GaussianModel(capacity=64)
    m.init_from_image(img, 20, seed=1)
    assert m.n == 20
    assert float(m.pos[:20].min()) >= 0 and float(m.pos[:20].max()) <= 1.01


def test_sparse_adam_reduces_loss():
    torch.manual_seed(0)
    model = GaussianModel(capacity=16)
    model.init_random(4, seed=0, scale_range=(math.log(0.08), math.log(0.2)))
    opt = SparseAdam(model.params(), lrs=[0.05, 0.05, 0.05, 0.05, 0.05])
    target = torch.rand(16, 16, 3)
    losses = []
    for _ in range(80):
        opt.zero_grad()
        pos, ls, rot, col, op = model.active()
        out = render_gaussians(pos, ls, rot, col, op, 16, 16, background=(0.5, 0.5, 0.5), max_opacity=model.amp_max)
        loss = l1_loss(out, target)
        loss.backward()
        opt.step(idx=torch.arange(model.n), decay=1.0)
        model.clamp_()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0] * 0.99


def test_ssim_identity_and_psnr():
    x = torch.rand(24, 24, 3)
    assert float(ssim(x, x)) > 0.999
    assert psnr(x, x) > 60
