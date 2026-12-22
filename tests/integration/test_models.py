import torch
from zero_image.training.tokenizer import SimpleTokenizer
from zero_image.training.models import (
    TextEncoder, GaussianSplatAutoencoder, LatentDiT, Diffusion, render_splats_batch,
)


def test_tokenizer_and_text_encoder():
    tok = SimpleTokenizer.build(["a red fox in the snow", "a fox jumps over a lazy dog", "red dog"], min_freq=1)
    ids, hs, mask = tok.encode_batch(["a red fox in the snow", "zebrafish quantum"])
    assert ids.shape[0] == 2 and mask.sum() > 0
    te = TextEncoder(vocab_size=tok.vocab_size, n_hash=tok.n_hash)
    cond = te(ids, hs, mask)
    assert cond.shape == (2, 128) and torch.isfinite(cond).all()


def test_autoencoder_forward_backward():
    torch.manual_seed(0)
    ae = GaussianSplatAutoencoder()
    x = torch.rand(2, 3, 64, 64)
    z, splats = ae(x)
    assert z.shape == (2, 64, 32)
    assert splats["pos"].shape[0] == 2 * 256
    imgs = render_splats_batch(splats, 2, 64, 64)
    assert imgs.shape == (2, 64, 64, 3)
    loss = imgs.mean()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in ae.parameters())


def test_latent_dit_and_ddim():
    torch.manual_seed(0)
    dit = LatentDiT()
    x = torch.randn(2, 64, 32)
    t = torch.tensor([10, 500])
    cond = torch.randn(2, 128)
    out = dit(x, t, cond)
    assert out.shape == (2, 64, 32)
    diff = Diffusion(T=50)
    z = diff.ddim_sample(dit, cond, steps=4, seed=0, shape=(2, 64, 32), guidance=1.0)
    assert z.shape == (2, 64, 32) and torch.isfinite(z).all()
