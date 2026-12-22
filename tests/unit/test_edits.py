import numpy as np
from zero_image.api.pipeline import _parse_edit_ops, _apply_ops


def test_parse_ops():
    ops = dict(_parse_edit_ops("make it black and white and darker"))
    assert ops.get("saturation") == 0.0 and ops.get("brightness", 0) < 0
    assert _parse_edit_ops("remove the car") == []


def test_apply_ops_grayscale_and_warmer():
    rng = np.random.default_rng(0)
    img = rng.random((16, 16, 3)).astype(np.float32)
    gray = _apply_ops(img, [("saturation", 0.0)])
    assert np.allclose(gray[..., 0], gray[..., 1], atol=1e-5)
    warm = _apply_ops(img, [("temperature", 0.5)])
    assert warm[..., 0].mean() > img[..., 0].mean()
    inv = _apply_ops(img, [("invert", 1.0)])
    assert np.allclose(inv, 1 - img, atol=1e-5)
